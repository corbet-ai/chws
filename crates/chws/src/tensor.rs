// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The one tensor type that crosses the back-end interface: a shape and a flat
//! row-major buffer of one of a few element types. Enough for token ids in,
//! vectors, mel frames, waveforms and cached state out; no arithmetic.

use std::fmt;

/// Element types a model boundary needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    /// IEEE half precision, carried as raw bits.
    F16,
    I64,
    I32,
    U8,
    Bool,
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::U8 => "u8",
            DType::Bool => "bool",
        })
    }
}

/// The values of a tensor, flat and row-major.
#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    F16(Vec<u16>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
}

impl Data {
    pub fn dtype(&self) -> DType {
        match self {
            Data::F32(_) => DType::F32,
            Data::F16(_) => DType::F16,
            Data::I64(_) => DType::I64,
            Data::I32(_) => DType::I32,
            Data::U8(_) => DType::U8,
            Data::Bool(_) => DType::Bool,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Data::F32(v) => v.len(),
            Data::F16(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::I32(v) => v.len(),
            Data::U8(v) => v.len(),
            Data::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A shaped buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Data,
}

/// A shape that does not match the number of values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeError {
    pub shape: Vec<usize>,
    pub len: usize,
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "shape {:?} needs {} values, got {}",
            self.shape,
            self.shape.iter().product::<usize>(),
            self.len
        )
    }
}

impl std::error::Error for ShapeError {}

impl Tensor {
    /// A tensor of `shape` over `data`; the shape must account for every value.
    pub fn new(shape: Vec<usize>, data: Data) -> Result<Tensor, ShapeError> {
        let want: usize = shape.iter().product();
        if want != data.len() {
            return Err(ShapeError {
                shape,
                len: data.len(),
            });
        }
        Ok(Tensor { shape, data })
    }

    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Result<Tensor, ShapeError> {
        Tensor::new(shape, Data::F32(v))
    }

    pub fn i64(shape: Vec<usize>, v: Vec<i64>) -> Result<Tensor, ShapeError> {
        Tensor::new(shape, Data::I64(v))
    }

    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.data {
            Data::F32(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<&[i64]> {
        match &self.data {
            Data::I64(v) => Some(v),
            _ => None,
        }
    }
}

/// Borrow a list of named tensors as the `(&str, &Tensor)` pairs
/// [`crate::Session::run`] takes.
pub fn named_refs(v: &[(String, Tensor)]) -> Vec<(&str, &Tensor)> {
    v.iter().map(|(n, t)| (n.as_str(), t)).collect()
}

/// What a session says about one of its inputs or outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// `None` when the model does not say (or the back end cannot tell).
    pub dtype: Option<DType>,
    /// One entry per dimension; `None` is a dynamic dimension.
    pub shape: Vec<Option<usize>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shape_must_match_the_values() {
        assert!(Tensor::f32(vec![2, 3], vec![0.0; 6]).is_ok());
        let e = Tensor::f32(vec![2, 3], vec![0.0; 5]).unwrap_err();
        assert!(e.to_string().contains("needs 6 values, got 5"), "{e}");
        // A scalar has an empty shape and one value.
        assert!(Tensor::i64(vec![], vec![7]).is_ok());
        assert!(Tensor::i64(vec![0, 4], vec![]).is_ok());
    }

    #[test]
    fn accessors_follow_the_element_type() {
        let t = Tensor::i64(vec![2], vec![1, 2]).unwrap();
        assert_eq!(t.dtype(), DType::I64);
        assert_eq!(t.as_i64(), Some(&[1, 2][..]));
        assert_eq!(t.as_f32(), None);
    }
}
