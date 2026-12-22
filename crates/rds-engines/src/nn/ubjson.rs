//! Universal Binary JSON (UBJSON, <https://ubjson.org>) read into a
//! [`serde_json::Value`]: the format XGBoost saves its models in (`.ubj`,
//! and the binary files TotalSegmentator's classifiers are, whatever their
//! names say).
//!
//! What XGBoost writes is all this reader takes: objects (`{` ... `}`, keys
//! as length-prefixed strings with no `S` marker), arrays plain or
//! optimised (`[$<type>#<count>`, the typed arrays XGBoost uses for every
//! tree), big-endian integers `i U I l L`, floats `d` (f32, kept exactly as
//! an f64) and `D`, strings `S`, `T F Z`. No-ops `N` are skipped; high
//! precision numbers `H` are refused.

use anyhow::{bail, Context, Result};
use serde_json::{Map, Number, Value};

/// Parse a whole UBJSON document.
pub fn parse(bytes: &[u8]) -> Result<Value> {
    let mut r = Reader { b: bytes, i: 0 };
    let m = r.marker()?;
    let v = r.value(m)?;
    Ok(v)
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.i.checked_add(n).context("UBJSON: length overflow")?;
        let s = self
            .b
            .get(self.i..end)
            .with_context(|| format!("UBJSON: truncated at byte {}", self.i))?;
        self.i = end;
        Ok(s)
    }

    fn marker(&mut self) -> Result<u8> {
        loop {
            let m = self.take(1)?[0];
            if m != b'N' {
                return Ok(m);
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn int(&mut self, m: u8) -> Result<i64> {
        Ok(match m {
            b'i' => i64::from(self.take(1)?[0] as i8),
            b'U' => i64::from(self.take(1)?[0]),
            b'I' => i64::from(i16::from_be_bytes(self.take(2)?.try_into()?)),
            b'l' => i64::from(i32::from_be_bytes(self.take(4)?.try_into()?)),
            b'L' => i64::from_be_bytes(self.take(8)?.try_into()?),
            other => bail!("UBJSON: {:?} is not an integer type", other as char),
        })
    }

    fn length(&mut self) -> Result<usize> {
        let m = self.marker()?;
        let n = self.int(m)?;
        usize::try_from(n).context("UBJSON: negative length")
    }

    fn string(&mut self) -> Result<String> {
        let n = self.length()?;
        Ok(String::from_utf8(self.take(n)?.to_vec())?)
    }

    fn value(&mut self, m: u8) -> Result<Value> {
        Ok(match m {
            b'i' | b'U' | b'I' | b'l' | b'L' => Value::from(self.int(m)?),
            b'd' => {
                let x = f32::from_be_bytes(self.take(4)?.try_into()?);
                number(f64::from(x))
            }
            b'D' => number(f64::from_be_bytes(self.take(8)?.try_into()?)),
            b'S' => Value::String(self.string()?),
            b'C' => Value::String((self.take(1)?[0] as char).to_string()),
            b'T' => Value::Bool(true),
            b'F' => Value::Bool(false),
            b'Z' => Value::Null,
            b'[' => {
                let mut typ = None;
                if self.peek() == Some(b'$') {
                    self.i += 1;
                    typ = Some(self.take(1)?[0]);
                }
                let mut count = None;
                if self.peek() == Some(b'#') {
                    self.i += 1;
                    count = Some(self.length()?);
                }
                let mut out = Vec::new();
                match (typ, count) {
                    (Some(t), Some(n)) => {
                        out.reserve(n.min(1 << 24));
                        for _ in 0..n {
                            out.push(self.value(t)?);
                        }
                    }
                    (None, Some(n)) => {
                        out.reserve(n.min(1 << 24));
                        for _ in 0..n {
                            let m = self.marker()?;
                            out.push(self.value(m)?);
                        }
                    }
                    (Some(_), None) => bail!("UBJSON: a typed array needs a count"),
                    (None, None) => loop {
                        let m = self.marker()?;
                        if m == b']' {
                            break;
                        }
                        out.push(self.value(m)?);
                    },
                }
                Value::Array(out)
            }
            b'{' => {
                let mut map = Map::new();
                if self.peek() == Some(b'$') || self.peek() == Some(b'#') {
                    bail!("UBJSON: optimised objects are not read");
                }
                loop {
                    while self.peek() == Some(b'N') {
                        self.i += 1;
                    }
                    if self.peek() == Some(b'}') {
                        self.i += 1;
                        break;
                    }
                    let k = self.string()?;
                    let m = self.marker()?;
                    let v = self.value(m)?;
                    map.insert(k, v);
                }
                Value::Object(map)
            }
            b'H' => bail!("UBJSON: high-precision numbers are not read"),
            other => bail!(
                "UBJSON: unknown marker {:?} at byte {}",
                other as char,
                self.i - 1
            ),
        })
    }
}

fn number(x: f64) -> Value {
    Number::from_f64(x)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objects_typed_arrays_and_numbers_read_as_json() {
        // {"a": [$d#i 2 1.5 -2.0], "b": "xy", "c": L 300, "d": T}
        let mut b = vec![b'{'];
        b.extend([b'i', 1, b'a', b'[', b'$', b'd', b'#', b'i', 2]);
        b.extend(1.5f32.to_be_bytes());
        b.extend((-2.0f32).to_be_bytes());
        b.extend([b'i', 1, b'b', b'S', b'U', 2, b'x', b'y']);
        b.extend([b'i', 1, b'c', b'L']);
        b.extend(300i64.to_be_bytes());
        b.extend([b'i', 1, b'd', b'T', b'N', b'}']);
        let v = parse(&b).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"a": [1.5, -2.0], "b": "xy", "c": 300, "d": true})
        );
        // Plain array of mixed values, closed by its marker.
        let v = parse(&[b'[', b'i', 7, b'Z', b'F', b']']).unwrap();
        assert_eq!(v, serde_json::json!([7, null, false]));
        assert!(parse(b"[i").is_err());
    }
}
