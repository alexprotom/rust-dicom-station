//! MeshGraphNet inference on the CPU.
//!
//! Follows PhysicsNeMo's `MeshGraphNet` (`mesh_edge_block.py`,
//! `mesh_node_block.py`, `mesh_graph_mlp.py`) with the settings of the
//! published lung checkpoint: ReLU, `LayerNorm` (eps 1e-5) at the end of
//! every MLP but the decoder's, mean aggregation. One processor step is
//!
//! ```text
//! e_k <- e_k + EdgeMLP([e_k, n_src(k), n_dst(k)])
//! n_i <- n_i + NodeMLP([mean of e_k over the edges k into i, n_i])
//! ```
//!
//! The lung template has 194,010 vertices and 1,184,718 directed edges, so
//! an edge block's concatenated input alone would be 1.8 GB. Each block
//! therefore runs in pieces of [`ROWS`] rows, one piece per task, and
//! updates its features in place: an edge reads only itself and the nodes, a
//! node only itself and the edges. The aggregation adds a node's edges in
//! the order PyTorch's `index_add_` meets them, so the result does not
//! depend on the thread count.

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::nn::linalg::{layer_norm, LAYER_NORM_EPS};
use crate::nn::params::Params;

/// Rows of one piece: enough for the matrix kernels to be worth calling,
/// little enough that a piece's activations stay in the cache.
const ROWS: usize = 1024;

/// The mesh as the network sees it: each undirected edge in both directions,
/// ordered by source and then destination (`torch_geometric`'s
/// `to_undirected`), with `[dx, dy, dz, |d|]` from source to destination.
pub struct Graph {
    pub nodes: usize,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    /// Four values an edge.
    pub features: Vec<f32>,
    /// The edges into node `i`: `into[start[i]..start[i + 1]]`, ascending.
    start: Vec<u32>,
    into: Vec<u32>,
}

impl Graph {
    pub fn from_triangles(points: &[[f32; 3]], triangles: &[[u32; 3]]) -> Graph {
        let mut pairs: Vec<(u32, u32)> = triangles
            .iter()
            .flat_map(|&[a, b, c]| [(a, b), (b, a), (b, c), (c, b), (c, a), (a, c)])
            .collect();
        pairs.par_sort_unstable();
        pairs.dedup();
        let nodes = points.len();
        let mut start = vec![0u32; nodes + 1];
        for &(_, d) in &pairs {
            start[d as usize + 1] += 1;
        }
        for i in 0..nodes {
            start[i + 1] += start[i];
        }
        let mut next = start.clone();
        let mut into = vec![0u32; pairs.len()];
        for (k, &(_, d)) in pairs.iter().enumerate() {
            into[next[d as usize] as usize] = k as u32;
            next[d as usize] += 1;
        }
        let features = pairs
            .par_iter()
            .flat_map_iter(|&(s, d)| {
                let (a, b) = (points[s as usize], points[d as usize]);
                let v = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                [v[0], v[1], v[2], len]
            })
            .collect();
        Graph {
            nodes,
            src: pairs.iter().map(|p| p.0).collect(),
            dst: pairs.iter().map(|p| p.1).collect(),
            features,
            start,
            into,
        }
    }

    pub fn edges(&self) -> usize {
        self.src.len()
    }
}

/// Linear layers with ReLU between them, and the LayerNorm at the end.
struct Mlp {
    /// Weight `[out, in]`, bias, in, out.
    layers: Vec<(Vec<f32>, Vec<f32>, usize, usize)>,
    norm: Option<(Vec<f32>, Vec<f32>)>,
}

impl Mlp {
    fn load(p: &Params, prefix: &str, dims: &[usize], norm: bool) -> Result<Mlp> {
        // `nn.Sequential`: linear, ReLU, linear, ReLU, ..., linear, norm.
        let layers = dims
            .windows(2)
            .enumerate()
            .map(|(k, d)| {
                let (w, b) = p.linear(&format!("{prefix}.model.{}", 2 * k), d[1], d[0])?;
                Ok((w.to_vec(), b.to_vec(), d[0], d[1]))
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = if norm {
            let (w, b) = p.norm(
                &format!("{prefix}.model.{}", 2 * layers.len() - 1),
                dims[dims.len() - 1],
            )?;
            Some((w.to_vec(), b.to_vec()))
        } else {
            None
        };
        Ok(Mlp { layers, norm })
    }

    fn inputs(&self) -> usize {
        self.layers[0].2
    }

    fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].3
    }

    /// `x` holds `rows` rows on the way in and the result on the way out;
    /// `y` is scratch.
    fn apply(&self, x: &mut Vec<f32>, y: &mut Vec<f32>, rows: usize) {
        for (k, (w, b, inp, out)) in self.layers.iter().enumerate() {
            debug_assert_eq!(x.len(), rows * inp);
            y.clear();
            y.resize(rows * out, 0.0);
            // SAFETY: `y` is rows x out, `x` rows x inp and `w` out x inp,
            // each with the strides given.
            unsafe {
                gemm::gemm(
                    rows,
                    *out,
                    *inp,
                    y.as_mut_ptr(),
                    1,
                    *out as isize,
                    false,
                    x.as_ptr(),
                    1,
                    *inp as isize,
                    w.as_ptr(),
                    *inp as isize,
                    1,
                    0.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }
            let relu = k + 1 < self.layers.len();
            for row in y.chunks_exact_mut(*out) {
                for (v, b) in row.iter_mut().zip(b) {
                    *v += b;
                    if relu {
                        *v = v.max(0.0);
                    }
                }
            }
            std::mem::swap(x, y);
        }
        if let Some((w, b)) = &self.norm {
            layer_norm(x, self.outputs(), w, b, LAYER_NORM_EPS);
        }
    }

    /// The MLP over `rows` rows that `fill(row, input)` writes, in parallel
    /// pieces; `put(output row, target row)` lands each in `target`.
    fn over(
        &self,
        target: &mut [f32],
        width: usize,
        fill: impl Fn(usize, &[f32], &mut [f32]) + Sync,
        put: impl Fn(&[f32], &mut [f32]) + Sync,
    ) {
        let inp = self.inputs();
        target
            .par_chunks_mut(ROWS * width)
            .enumerate()
            .for_each_init(
                || (Vec::new(), Vec::new()),
                |(x, y), (piece, rows)| {
                    let n = rows.len() / width;
                    x.clear();
                    x.resize(n * inp, 0.0);
                    for r in 0..n {
                        fill(
                            piece * ROWS + r,
                            &rows[r * width..(r + 1) * width],
                            &mut x[r * inp..(r + 1) * inp],
                        );
                    }
                    self.apply(x, y, n);
                    for (o, t) in x
                        .chunks_exact(self.outputs())
                        .zip(rows.chunks_exact_mut(width))
                    {
                        put(o, t);
                    }
                },
            );
    }
}

/// The network: what its checkpoint holds under `model_state_dict`.
pub struct MeshGraphNet {
    hidden: usize,
    node_encoder: Mlp,
    edge_encoder: Mlp,
    /// Edge block and node block of each processor step.
    steps: Vec<(Mlp, Mlp)>,
    decoder: Mlp,
}

/// The network's sizes, from the checkpoint's metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub node_inputs: usize,
    pub edge_inputs: usize,
    pub outputs: usize,
    pub steps: usize,
    pub hidden: usize,
    /// Hidden layers of every MLP.
    pub layers: usize,
}

impl MeshGraphNet {
    pub fn load(p: &Params, s: &Shape) -> Result<MeshGraphNet> {
        if s.steps == 0 || s.hidden == 0 || s.layers == 0 {
            bail!("a mesh network without layers");
        }
        let h = s.hidden;
        let dims = |inp: usize, out: usize| -> Vec<usize> {
            let mut d = vec![inp];
            d.extend(std::iter::repeat_n(h, s.layers));
            d.push(out);
            d
        };
        let layer = |k: usize, what: &str| format!("processor.processor_layers.{k}.{what}");
        Ok(MeshGraphNet {
            hidden: h,
            node_encoder: Mlp::load(p, "node_encoder", &dims(s.node_inputs, h), true)?,
            edge_encoder: Mlp::load(p, "edge_encoder", &dims(s.edge_inputs, h), true)?,
            steps: (0..s.steps)
                .map(|k| {
                    Ok((
                        Mlp::load(p, &layer(2 * k, "edge_mlp"), &dims(3 * h, h), true)?,
                        Mlp::load(p, &layer(2 * k + 1, "node_mlp"), &dims(2 * h, h), true)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
            decoder: Mlp::load(p, "node_decoder", &dims(h, s.outputs), false)?,
        })
    }

    /// The output of every node, row after row, for the node features
    /// `nodes` (one row a node). `stop` is polled between blocks; `None`
    /// when it said so.
    pub fn forward(&self, g: &Graph, nodes: &[f32], stop: &dyn Fn() -> bool) -> Option<Vec<f32>> {
        let h = self.hidden;
        let (ni, ei) = (self.node_encoder.inputs(), self.edge_encoder.inputs());
        assert_eq!(nodes.len(), g.nodes * ni);
        assert_eq!(g.features.len(), g.edges() * ei);
        let copy = |o: &[f32], t: &mut [f32]| t.copy_from_slice(o);
        let add = |o: &[f32], t: &mut [f32]| {
            for (t, o) in t.iter_mut().zip(o) {
                *t += o;
            }
        };
        let mut n = vec![0f32; g.nodes * h];
        self.node_encoder.over(
            &mut n,
            h,
            |i, _, x| x.copy_from_slice(&nodes[i * ni..(i + 1) * ni]),
            copy,
        );
        let mut e = vec![0f32; g.edges() * h];
        self.edge_encoder.over(
            &mut e,
            h,
            |k, _, x| x.copy_from_slice(&g.features[k * ei..(k + 1) * ei]),
            copy,
        );
        for (edge, node) in &self.steps {
            if stop() {
                return None;
            }
            edge.over(
                &mut e,
                h,
                |k, own, x| {
                    let at = |i: u32| &n[i as usize * h..(i as usize + 1) * h];
                    x[..h].copy_from_slice(own);
                    x[h..2 * h].copy_from_slice(at(g.src[k]));
                    x[2 * h..].copy_from_slice(at(g.dst[k]));
                },
                add,
            );
            if stop() {
                return None;
            }
            node.over(
                &mut n,
                h,
                |i, own, x| {
                    let into = &g.into[g.start[i] as usize..g.start[i + 1] as usize];
                    let (mean, rest) = x.split_at_mut(h);
                    for &k in into {
                        let k = k as usize;
                        for (m, v) in mean.iter_mut().zip(&e[k * h..(k + 1) * h]) {
                            *m += v;
                        }
                    }
                    let count = into.len().max(1) as f32;
                    for m in mean {
                        *m /= count;
                    }
                    rest.copy_from_slice(own);
                },
                add,
            );
        }
        let width = self.decoder.outputs();
        let mut out = vec![0f32; g.nodes * width];
        self.decoder.over(
            &mut out,
            width,
            |i, _, x| x.copy_from_slice(&n[i * h..(i + 1) * h]),
            copy,
        );
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::cache::load_safetensors;
    use std::path::Path;

    #[test]
    fn a_graph_has_each_edge_both_ways() {
        let points = [[0.0; 3], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]];
        // Two triangles sharing the edge 1-2.
        let g = Graph::from_triangles(&points, &[[0, 1, 2], [2, 1, 3]]);
        let pairs: Vec<(u32, u32)> = g.src.iter().copied().zip(g.dst.iter().copied()).collect();
        assert_eq!(
            pairs,
            [
                (0, 1),
                (0, 2),
                (1, 0),
                (1, 2),
                (1, 3),
                (2, 0),
                (2, 1),
                (2, 3),
                (3, 1),
                (3, 2)
            ]
        );
        assert_eq!(g.features[3 * 4..4 * 4], [-3.0, 4.0, 0.0, 5.0]);
        // Into node 1: from 0, 2 and 3, in that order.
        let into = &g.into[g.start[1] as usize..g.start[2] as usize];
        assert_eq!(into, [0, 6, 8]);
    }

    /// A small network with random weights on a small closed surface, and
    /// what PyTorch computed with PhysicsNeMo's layers written out.
    #[test]
    fn follows_pytorch() {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/lungmotion-mgn.safetensors"
        ));
        let mut t = load_safetensors(path).unwrap();
        let points = t.remove("points").unwrap();
        let tris = t.remove("triangles").unwrap();
        let nodes = t.remove("nodes").unwrap();
        let want = t.remove("output").unwrap();
        let points: Vec<[f32; 3]> = points.data.as_chunks::<3>().0.to_vec();
        let tris: Vec<[u32; 3]> = tris
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| c.map(|v| v as u32))
            .collect();
        let shape = Shape {
            node_inputs: 10,
            edge_inputs: 4,
            outputs: 3,
            steps: 3,
            hidden: 16,
            layers: 2,
        };
        let net = MeshGraphNet::load(&Params::new(t), &shape).unwrap();
        let g = Graph::from_triangles(&points, &tris);
        let got = net.forward(&g, &nodes.data, &|| false).unwrap();
        assert_eq!(got.len(), want.data.len());
        let worst = got
            .iter()
            .zip(&want.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 2e-5, "off by {worst}");
        assert!(net.forward(&g, &nodes.data, &|| true).is_none());
    }
}
