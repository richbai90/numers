use crate::buffer::Buffer;
use std::{
    marker::PhantomData,
    ops::{Index, IndexMut},
};

/// Marker trait for memory layouts
pub trait MemoryLayout: Send + Sync + 'static {
    fn calc_stride(shape: &[usize]) -> Vec<usize>;
    fn calc_contiguous_index(shape: &[usize], index: &[usize]) -> usize;
    fn contiguous_linear_index_to_nd(linear_idx: usize, shape: &[usize]) -> Vec<usize>;
}

/// Typestate for C-style contiguous memory
#[derive(Debug, Clone, Copy)]
pub struct RowMajor;
impl MemoryLayout for RowMajor {
    fn calc_stride(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![0; shape.len()];
        let mut current_stride = 1;

        for i in (0..shape.len()).rev() {
            strides[i] = current_stride;
            current_stride *= shape[i];
        }

        strides
    }

    fn calc_contiguous_index(shape: &[usize], index: &[usize]) -> usize {
        assert_index_in_bounds(shape, index);
        let mut flat_idx = 0;
        for (&idx, &dim) in index.iter().zip(shape.iter()) {
            flat_idx = flat_idx * dim + idx;
        }
        flat_idx
    }

    fn contiguous_linear_index_to_nd(mut linear_idx: usize, shape: &[usize]) -> Vec<usize> {
        let mut index = vec![0; shape.len()];
        for i in (0..shape.len()).rev() {
            index[i] = linear_idx % shape[i];
            linear_idx /= shape[i];
        }
        index
    }
}

/// Typestate for Fortran-style contiguous memory
#[derive(Debug, Clone, Copy)]
pub struct ColMajor;
impl MemoryLayout for ColMajor {
    fn calc_stride(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![0; shape.len()];
        let mut current_stride = 1;
        for i in 0..shape.len() {
            strides[i] = current_stride;
            current_stride *= shape[i];
        }

        strides
    }

    fn calc_contiguous_index(shape: &[usize], index: &[usize]) -> usize {
        assert_index_in_bounds(shape, index);
        let mut flat_idx = 0;
        let mut stride = 1;
        for (&idx, &dim) in index.iter().zip(shape.iter()) {
            flat_idx += idx * stride;
            stride *= dim;
        }
        flat_idx
    }

    fn contiguous_linear_index_to_nd(mut linear_idx: usize, shape: &[usize]) -> Vec<usize> {
        let mut index = vec![0; shape.len()];
        for i in 0..shape.len() {
            index[i] = linear_idx % shape[i];
            linear_idx /= shape[i];
        }
        index
    }
}

/// Shared read-only metadata for n-dimensional arrays.
///
/// `Tensor` and `View` both implement this trait, but only `Tensor` guarantees
/// contiguous physical storage.
pub trait NdArray {
    type Dtype: Send + Sync;
    type Layout: MemoryLayout;
    /// Returns a reference to the underlying data buffer.
    fn buffer(&self) -> &Buffer<Self::Dtype>;

    /// Returns the sizes of each dimension.
    fn shape(&self) -> &[usize];

    /// Returns the number of logical elements.
    fn len(&self) -> usize {
        logical_size(self.shape())
    }

    /// Returns whether the array has no logical elements.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A contiguous, multi-dimensional array.
///
/// `Tensor` has no stride or offset metadata: its physical layout is guaranteed
/// to match its logical shape and store order.
#[derive(Debug)]
pub struct Tensor<T: Send + Sync, L: MemoryLayout> {
    /// The underlying data buffer storing the tensor's elements.
    pub(crate) buffer: Buffer<T>,
    /// The sizes of each dimension in the tensor.
    pub(crate) shape: Vec<usize>,
    pub(crate) _layout: PhantomData<L>,
}

impl<T: Send + Sync, L: MemoryLayout> Clone for Tensor<T, L> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            shape: self.shape.clone(),
            _layout: self._layout,
        }
    }
}

/// A strided view into a tensor buffer.
///
/// `View` can represent slices and other layouts that do not guarantee
/// contiguous physical storage.
#[derive(Debug)]
pub struct View<T: Send + Sync, L: MemoryLayout> {
    /// The underlying data buffer storing the viewed elements.
    pub(crate) buffer: Buffer<T>,
    /// The logical sizes of each viewed dimension.
    pub(crate) shape: Vec<usize>,
    /// The step size (in elements) needed to traverse each dimension.
    pub(crate) stride: Vec<usize>,
    /// The starting index in the buffer where the view begins.
    pub(crate) offset: usize,
    /// Marker for the memory layout
    pub(crate) _layout: PhantomData<L>,
}

impl<T: Send + Sync, L: MemoryLayout> Clone for View<T, L> {
    fn clone(&self) -> Self {
        Self {
            buffer: self.buffer.clone(),
            shape: self.shape.clone(),
            stride: self.stride.clone(),
            offset: self.offset,
            _layout: self._layout,
        }
    }
}

#[inline]
pub(crate) fn logical_size(shape: &[usize]) -> usize {
    shape.iter().product()
}

#[inline]
fn assert_index_in_bounds(shape: &[usize], index: &[usize]) {
    assert_eq!(
        index.len(),
        shape.len(),
        "Index dimensions do not match tensor dimensions"
    );

    for (i, &idx) in index.iter().enumerate() {
        assert!(
            idx < shape[i],
            "Index {} out of bounds for dimension of size {}",
            idx,
            shape[i]
        );
    }
}

#[inline]
pub(crate) fn calc_strided_index(
    stride: &[usize],
    offset: usize,
    shape: &[usize],
    index: &[usize],
) -> usize {
    assert_index_in_bounds(shape, index);

    let mut flat_idx = offset;
    for (i, &idx) in index.iter().enumerate() {
        flat_idx += idx * stride[i];
    }
    flat_idx
}

fn assert_valid_permutation(axes: &[usize], rank: usize) {
    assert_eq!(
        axes.len(),
        rank,
        "Permutation rank ({}) must match array rank ({})",
        axes.len(),
        rank
    );

    let mut seen = vec![false; rank];
    for &axis in axes {
        assert!(axis < rank, "Permutation axis {} out of bounds", axis);
        assert!(
            !seen[axis],
            "Permutation axis {} appears more than once",
            axis
        );
        seen[axis] = true;
    }
}

fn broadcast_shape_and_stride(
    shape: &[usize],
    stride: &[usize],
    target_shape: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    assert!(
        target_shape.len() >= shape.len(),
        "Cannot broadcast rank {} array to rank {} shape",
        shape.len(),
        target_shape.len()
    );

    let rank_offset = target_shape.len() - shape.len();
    let mut broadcast_stride = vec![0; target_shape.len()];

    for (target_dim, &target_size) in target_shape.iter().enumerate() {
        if target_dim < rank_offset {
            continue;
        }

        let source_dim = target_dim - rank_offset;
        let source_size = shape[source_dim];

        if source_size == target_size {
            broadcast_stride[target_dim] = stride[source_dim];
        } else if source_size == 1 {
            broadcast_stride[target_dim] = 0;
        } else {
            panic!(
                "Cannot broadcast dimension {} from size {} to size {}",
                source_dim, source_size, target_size
            );
        }
    }

    (target_shape.to_vec(), broadcast_stride)
}

impl<T: Send + Sync> NdArray<T> for Tensor<T> {
    fn buffer(&self) -> &Buffer<T> {
        &self.buffer
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn order(&self) -> &LayoutOrder {
        &self.order
    }
}

impl<T: Send + Sync> Tensor<T> {
    /// Creates a new `Tensor` with the specified shape, order, and optional data.
    ///
    /// `Tensor` is always contiguous. If data is provided, its length must match
    /// the logical size implied by `shape`.
    pub fn new(shape: &[usize], order: Option<LayoutOrder>, data: Option<Vec<T>>) -> Self
    where
        T: Default + Clone,
    {
        let size = logical_size(shape);
        let raw_vec = data.unwrap_or_else(|| vec![T::default(); size]);
        Self::from_vec(shape, order, raw_vec)
    }

    /// Creates a contiguous tensor from existing data.
    pub fn from_vec(shape: &[usize], order: Option<LayoutOrder>, data: Vec<T>) -> Self {
        let size = logical_size(shape);
        assert_eq!(
            data.len(),
            size,
            "Provided data length ({}) does not match tensor size ({})",
            data.len(),
            size
        );

        Tensor {
            buffer: Buffer::new(data),
            shape: shape.to_vec(),
            order: order.unwrap_or(LayoutOrder::RowMajor),
        }
    }

    /// Calculates the contiguous strides for a shape and store order.
    #[inline]
    pub fn calc_stride(shape: &[usize], order: &LayoutOrder) -> Vec<usize> {
        calc_stride(shape, order)
    }

    /// Backward-compatible alias used by the internal tests.
    #[inline]
    fn _calc_stride(shape: &[usize], order: &LayoutOrder) -> Vec<usize> {
        calc_stride(shape, order)
    }

    /// Calculates the 1D physical offset from an N-dimensional logical index.
    #[inline]
    fn calc_index(&self, index: &[usize]) -> usize {
        calc_contiguous_index(&self.shape, &self.order, index)
    }

    /// Returns a reference to the underlying data buffer.
    pub fn buffer(&self) -> &Buffer<T> {
        <Self as NdArray<T>>::buffer(self)
    }

    /// Returns the sizes of each dimension.
    pub fn shape(&self) -> &[usize] {
        <Self as NdArray<T>>::shape(self)
    }

    /// Returns the memory layout order.
    pub fn order(&self) -> &LayoutOrder {
        <Self as NdArray<T>>::order(self)
    }

    /// Returns the logical contiguous strides for this tensor.
    pub fn stride(&self) -> Vec<usize> {
        calc_stride(&self.shape, &self.order)
    }

    /// Returns the physical offset. Contiguous tensors always start at zero.
    pub fn offset(&self) -> usize {
        0
    }

    /// Returns `true`; contiguity is a structural guarantee of `Tensor`.
    pub fn is_contiguous(&self) -> bool {
        true
    }

    /// Returns a cheap clone of this contiguous tensor.
    pub fn as_contiguous(&self) -> Self {
        self.clone()
    }

    /// Creates a zero-cost strided view of this contiguous tensor.
    pub fn as_view(&self) -> View<T> {
        View {
            buffer: self.buffer.clone(),
            shape: self.shape.clone(),
            stride: calc_stride(&self.shape, &self.order),
            offset: 0,
            order: self.order,
        }
    }

    /// Consumes this tensor and returns its strided view representation.
    pub fn into_view(self) -> View<T> {
        let stride = calc_stride(&self.shape, &self.order);
        View {
            buffer: self.buffer,
            shape: self.shape,
            stride,
            offset: 0,
            order: self.order,
        }
    }

    /// Reorders the shape dimensions without copying data.
    ///
    /// This operation only changes contiguous tensor metadata. It does not
    /// reorder strides, so the result remains a `Tensor`.
    ///
    /// Prefer this over [`Tensor::reshape`] when you only need to rearrange the
    /// existing shape and want to keep the compile-time contiguity guarantee.
    ///
    /// ```
    /// use numer_core::tensor::Tensor;
    ///
    /// let tensor = Tensor::from_vec(&[2, 3], None, vec![0, 1, 2, 3, 4, 5]);
    /// let permuted = tensor.permute(&[1, 0]);
    ///
    /// assert!(permuted.is_contiguous());
    /// assert_eq!(permuted.shape(), &[3, 2]);
    /// ```
    pub fn permute(&self, axes: &[usize]) -> Self {
        assert_valid_permutation(axes, self.shape.len());

        Tensor {
            buffer: self.buffer.clone(),
            shape: axes.iter().map(|&axis| self.shape[axis]).collect(),
            order: self.order,
        }
    }

    /// Slices a specific dimension, returning a strided view.
    pub fn slice_dim(&self, dim: usize, start: usize, end: usize) -> View<T> {
        self.as_view().slice_dim(dim, start, end)
    }

    /// Reorders dimensions and strides without copying data.
    ///
    /// Because this can break contiguity, the result is a `View`.
    ///
    /// # Warning
    ///
    /// If you only need to rearrange the existing shape and still want a
    /// contiguous `Tensor`, use [`Tensor::permute`] instead. `reshape` is the
    /// strided path: it returns a [`View`] and may make tensor-only fast paths
    /// unavailable until the view is explicitly compacted with
    /// [`View::into_tensor`].
    ///
    /// Rust cannot warn only for the "simple shape permutation" case because
    /// `axes` is a runtime value. Marking this method as deprecated would warn
    /// on every valid reshape call too, so the distinction is documented here.
    ///
    /// ```
    /// use numer_core::tensor::Tensor;
    ///
    /// let tensor = Tensor::from_vec(&[2, 3], None, vec![0, 1, 2, 3, 4, 5]);
    /// let view = tensor.reshape(&[1, 0]);
    ///
    /// assert!(!view.is_contiguous());
    /// assert_eq!(view.shape(), &[3, 2]);
    /// assert_eq!(view.stride(), &[1, 3]);
    /// ```
    pub fn reshape(&self, axes: &[usize]) -> View<T> {
        self.as_view().reshape(axes)
    }

    /// Broadcasts this tensor to `target_shape` without copying data.
    ///
    /// Expanded dimensions use stride `0`, so all logical elements along that
    /// dimension refer to the same physical element.
    pub fn broadcast_to(&self, target_shape: &[usize]) -> View<T> {
        self.as_view().broadcast_to(target_shape)
    }
}

impl<T: Send + Sync> Index<&[usize]> for Tensor<T> {
    type Output = T;

    fn index(&self, index: &[usize]) -> &Self::Output {
        let flat_idx = self.calc_index(index);
        &self.buffer.as_slice()[flat_idx]
    }
}

impl<T: Send + Sync + Clone> IndexMut<&[usize]> for Tensor<T> {
    fn index_mut(&mut self, index: &[usize]) -> &mut Self::Output {
        let flat_idx = self.calc_index(index);
        &mut self.buffer.as_mut_slice()[flat_idx]
    }
}

impl<T: Send + Sync> NdArray<T> for View<T> {
    fn buffer(&self) -> &Buffer<T> {
        &self.buffer
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }
}

impl<T: Send + Sync> View<T> {
    /// Calculates the contiguous strides for a shape and store order.
    #[inline]
    pub fn calc_stride(shape: &[usize], order: &LayoutOrder) -> Vec<usize> {
        calc_stride(shape, order)
    }

    /// Calculates the 1D physical offset from an N-dimensional logical index.
    #[inline]
    pub(crate) fn calc_index(&self, index: &[usize]) -> usize {
        calc_strided_index(&self.stride, self.offset, &self.shape, index)
    }

    /// Returns a reference to the underlying data buffer.
    pub fn buffer(&self) -> &Buffer<<View<T> as NdArray>::Dtype> {
        NdArray::buffer(self)
    }

    /// Returns the sizes of each dimension.
    pub fn shape(&self) -> &[usize] {
        <Self as NdArray<T>>::shape(self)
    }

    /// Returns the step size (in elements) needed to traverse each dimension.
    pub fn stride(&self) -> &[usize] {
        &self.stride
    }

    /// Returns the starting index in the buffer where the view data begins.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Returns whether this view's current metadata describes a contiguous span.
    ///
    /// This is a runtime property of `View`, not a type-level guarantee.
    pub fn is_contiguous(&self) -> bool {
        let mut expected_stride = 1;

        match self.order {
            LayoutOrder::RowMajor => {
                for i in (0..self.shape.len()).rev() {
                    if self.shape[i] == 1 {
                        continue;
                    }
                    if self.stride[i] != expected_stride {
                        return false;
                    }
                    expected_stride *= self.shape[i];
                }
            }
            LayoutOrder::ColumnMajor => {
                for i in 0..self.shape.len() {
                    if self.shape[i] == 1 {
                        continue;
                    }
                    if self.stride[i] != expected_stride {
                        return false;
                    }
                    expected_stride *= self.shape[i];
                }
            }
        }

        true
    }

    /// Slices a specific dimension, returning a new strided view.
    pub fn slice_dim(&self, dim: usize, start: usize, end: usize) -> Self {
        assert!(dim < self.shape.len(), "Dimension out of bounds");
        assert!(start < end && end <= self.shape[dim], "Invalid slice range");

        let mut new_shape = self.shape.clone();
        new_shape[dim] = end - start;

        View {
            buffer: self.buffer.clone(),
            shape: new_shape,
            stride: self.stride.clone(),
            offset: self.offset + (start * self.stride[dim]),
            order: self.order,
        }
    }

    /// Reorders dimensions and strides without copying data.
    ///
    /// Because this can break contiguity, the result stays in the `View`
    /// typestate.
    ///
    /// # Warning
    ///
    /// This is the strided reshape operation. If you are starting from a
    /// [`Tensor`] and only need to rearrange the shape while preserving
    /// contiguous tensor semantics, use [`Tensor::permute`] before creating a
    /// view. Use `reshape` when you explicitly want the view's strides to be
    /// rearranged with its dimensions.
    pub fn reshape(&self, axes: &[usize]) -> Self {
        assert_valid_permutation(axes, self.shape.len());

        let shape = axes.iter().map(|&axis| self.shape[axis]).collect();
        let stride = axes.iter().map(|&axis| self.stride[axis]).collect();

        View {
            buffer: self.buffer.clone(),
            shape,
            stride,
            offset: self.offset,
            order: self.order,
        }
    }

    /// Broadcasts this view to `target_shape` without copying data.
    ///
    /// Missing leading dimensions and expanded singleton dimensions use stride
    /// `0`, matching standard broadcasting semantics.
    pub fn broadcast_to(&self, target_shape: &[usize]) -> Self {
        let (shape, stride) = broadcast_shape_and_stride(&self.shape, &self.stride, target_shape);

        View {
            buffer: self.buffer.clone(),
            shape,
            stride,
            offset: self.offset,
        }
    }
}

impl<T: Send + Sync + Clone, L: MemoryLayout> View<T, L> {
    /// Forces allocation and compacts this strided view into a contiguous tensor.
    pub fn into_tensor(&self) -> Tensor<T> {
        let size = logical_size(&self.shape);
        let mut new_data = Vec::with_capacity(size);
        let slice = self.buffer.as_slice();

        for linear_idx in 0..size {
            let idx = contiguous_linear_index_to_nd(linear_idx, &self.shape, &self.order);
            let flat_idx = self.calc_index(&idx);
            new_data.push(slice[flat_idx].clone());
        }

        Tensor::from_vec(&self.shape, Some(self.order), new_data)
    }

    /// Alias for `into_tensor` for callers that prefer standard borrowing names.
    pub fn to_tensor(&self) -> Tensor<T, L> {
        self.into_tensor()
    }
}

impl<T: Send + Sync, L: MemoryLayout> Index<&[usize]> for View<T, L> {
    type Output = T;

    fn index(&self, index: &[usize]) -> &Self::Output {
        let flat_idx = self.calc_index(index);
        &self.buffer.as_slice()[flat_idx]
    }
}

impl<T: Send + Sync + Clone, L: MemoryLayout> IndexMut<&[usize]> for View<T, L> {
    fn index_mut(&mut self, index: &[usize]) -> &mut Self::Output {
        let flat_idx = self.calc_index(index);
        &mut self.buffer.as_mut_slice()[flat_idx]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calc_stride_row_major() {
        let shape = vec![2, 3, 4];
        let order = LayoutOrder::RowMajor;
        let strides = Tensor::<f32>::_calc_stride(&shape, &order);
        assert_eq!(strides, vec![12, 4, 1]);
    }

    #[test]
    fn test_calc_stride_column_major() {
        let shape = vec![2, 3, 4];
        let order = LayoutOrder::ColumnMajor;
        let strides = Tensor::<f32>::_calc_stride(&shape, &order);
        assert_eq!(strides, vec![1, 2, 6]);
    }

    #[test]
    fn test_calc_stride_empty_shape() {
        let shape = vec![];
        let order = LayoutOrder::RowMajor;
        let strides = Tensor::<f32>::_calc_stride(&shape, &order);
        assert_eq!(strides, vec![]);
    }

    #[test]
    fn test_calc_stride_1d() {
        let shape = vec![10];
        let order = LayoutOrder::RowMajor;
        let strides = Tensor::<f32>::_calc_stride(&shape, &order);
        assert_eq!(strides, vec![1]);
    }

    #[test]
    fn test_calc_stride_with_zeros() {
        let shape = vec![2, 0, 4];
        let order = LayoutOrder::RowMajor;
        let strides = Tensor::<f32>::_calc_stride(&shape, &order);
        assert_eq!(strides, vec![0, 4, 1]);
    }

    #[test]
    fn tensor_is_contiguous_by_construction() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));

        assert!(tensor.is_contiguous());
        assert_eq!(tensor.offset(), 0);
        assert_eq!(tensor.stride(), vec![3, 1]);
        assert_eq!(tensor[&[1, 2]], 5);
    }

    #[test]
    fn tensor_permute_preserves_tensor_typestate() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let permuted = tensor.permute(&[1, 0]);

        assert_eq!(permuted.shape(), &[3, 2]);
        assert!(permuted.is_contiguous());
        assert_eq!(permuted.stride(), vec![2, 1]);
        assert_eq!(permuted[&[2, 1]], 5);
    }

    #[test]
    fn tensor_slice_returns_strided_view() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let view = tensor.slice_dim(1, 1, 3);

        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view.stride(), &[3, 1]);
        assert_eq!(view.offset(), 1);
        assert!(!view.is_contiguous());
        assert_eq!(view[&[0, 0]], 1);
        assert_eq!(view[&[1, 1]], 5);
    }

    #[test]
    fn tensor_reshape_returns_strided_view() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let view = tensor.reshape(&[1, 0]);

        assert_eq!(view.shape(), &[3, 2]);
        assert_eq!(view.stride(), &[1, 3]);
        assert_eq!(view.offset(), 0);
        assert!(!view.is_contiguous());
        assert_eq!(view[&[0, 0]], 0);
        assert_eq!(view[&[2, 1]], 5);
    }

    #[test]
    fn tensor_broadcast_returns_zero_stride_view() {
        let tensor = Tensor::<i32>::new(&[3], None, Some(vec![10, 20, 30]));
        let view = tensor.broadcast_to(&[2, 3]);

        assert_eq!(view.shape(), &[2, 3]);
        assert_eq!(view.stride(), &[0, 1]);
        assert_eq!(view[&[0, 2]], 30);
        assert_eq!(view[&[1, 2]], 30);

        let compact = view.into_tensor();
        assert_eq!(compact.buffer().as_slice(), &[10, 20, 30, 10, 20, 30]);
    }

    #[test]
    fn reshaped_view_can_be_broadcast() {
        let tensor = Tensor::<i32>::new(&[2, 1, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let view = tensor.reshape(&[1, 0, 2]).broadcast_to(&[4, 2, 3]);

        assert_eq!(view.shape(), &[4, 2, 3]);
        assert_eq!(view.stride(), &[0, 3, 1]);
        assert_eq!(view[&[0, 0, 0]], 0);
        assert_eq!(view[&[3, 1, 2]], 5);
    }

    #[test]
    #[should_panic(expected = "Permutation axis 0 appears more than once")]
    fn permute_rejects_duplicate_axes() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));

        let _ = tensor.permute(&[0, 0]);
    }

    #[test]
    #[should_panic(expected = "Cannot broadcast dimension 1 from size 3 to size 4")]
    fn broadcast_rejects_incompatible_shapes() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));

        let _ = tensor.broadcast_to(&[2, 4]);
    }

    #[test]
    fn view_into_tensor_compacts_strided_memory() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let view = tensor.slice_dim(1, 1, 3);
        let compact = view.into_tensor();

        assert_eq!(compact.shape(), &[2, 2]);
        assert!(compact.is_contiguous());
        assert_eq!(compact.buffer().as_slice(), &[1, 2, 4, 5]);
        assert_eq!(compact[&[1, 1]], 5);
    }

    #[test]
    fn view_reshape_reorders_strides_without_compaction() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let view = tensor.as_view().reshape(&[1, 0]);

        assert_eq!(view.shape(), &[3, 2]);
        assert_eq!(view.stride(), &[1, 3]);
        assert_eq!(view[&[2, 1]], 5);
    }

    #[test]
    fn non_contiguous_view_can_reshape_axes() {
        let tensor = Tensor::<i32>::new(&[2, 3], None, Some(vec![0, 1, 2, 3, 4, 5]));
        let view = tensor.slice_dim(1, 1, 3);
        let reshaped = view.reshape(&[1, 0]);

        assert_eq!(reshaped.shape(), &[2, 2]);
        assert_eq!(reshaped.stride(), &[1, 3]);
        assert_eq!(reshaped.offset(), 1);
        assert_eq!(reshaped[&[1, 1]], 5);
    }
}
