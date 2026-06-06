use crate::tensor::{Tensor, View, contiguous_linear_index_to_nd};
use rayon::prelude::*;
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

macro_rules! impl_bin_op {
    ($trait:ident, $fn_name:ident) => {
        impl<T> $trait<&Tensor<T>> for &Tensor<T>
        where
            T: Send + Sync + Copy + $trait<Output = T>,
        {
            type Output = Tensor<T>;

            fn $fn_name(self, rhs: &Tensor<T>) -> Self::Output {
                assert_eq!(self.shape, rhs.shape, "Tensor shapes must match");

                let lhs_slice = self.buffer.as_slice();
                let rhs_slice = rhs.buffer.as_slice();

                let result_data: Vec<T> = lhs_slice
                    .par_iter()
                    .zip(rhs_slice.par_iter())
                    .map(|(&a, &b)| a.$fn_name(b))
                    .collect();

                Tensor::from_vec(&self.shape, Some(self.order), result_data)
            }
        }
    };
}

macro_rules! impl_bin_op_scalar {
    ($trait:ident, $fn_name:ident) => {
        impl<T> $trait<T> for &Tensor<T>
        where
            T: Send + Sync + Copy + $trait<Output = T>,
        {
            type Output = Tensor<T>;

            fn $fn_name(self, rhs: T) -> Self::Output {
                let result_data: Vec<T> = self
                    .buffer
                    .as_slice()
                    .par_iter()
                    .map(|&a| a.$fn_name(rhs))
                    .collect();

                Tensor::from_vec(&self.shape, Some(self.order), result_data)
            }
        }
    };
}

macro_rules! impl_assign_op {
    ($trait:ident, $fn_name:ident) => {
        impl<T> $trait<&Tensor<T>> for Tensor<T>
        where
            T: Send + Sync + Copy + $trait,
        {
            fn $fn_name(&mut self, rhs: &Tensor<T>) {
                assert_eq!(self.shape, rhs.shape, "Tensor shapes must match");

                let lhs_slice = self.buffer.as_mut_slice();
                let rhs_slice = rhs.buffer.as_slice();

                lhs_slice
                    .par_iter_mut()
                    .zip(rhs_slice.par_iter())
                    .for_each(|(a, &b)| a.$fn_name(b));
            }
        }
    };
}

macro_rules! impl_assign_op_scalar {
    ($trait:ident, $fn_name:ident) => {
        impl<T> $trait<T> for Tensor<T>
        where
            T: Send + Sync + Copy + $trait,
        {
            fn $fn_name(&mut self, rhs: T) {
                self.buffer
                    .as_mut_slice()
                    .par_iter_mut()
                    .for_each(|a| a.$fn_name(rhs));
            }
        }
    };
}

impl<T> Tensor<T>
where
    T: Send + Sync + Copy + AddAssign<T>,
{
    /// Explicitly adds a strided view into this contiguous tensor.
    ///
    /// This method is intentionally named instead of overloading `+=` for
    /// `View`, so callers can see that the operation performs strided traversal.
    pub fn add_assign_view(&mut self, rhs: &View<T>) {
        assert_eq!(self.shape, rhs.shape, "Tensor shapes must match");

        let shape = self.shape.clone();
        let order = self.order;
        let size = shape.iter().product();
        let lhs_slice = self.buffer.as_mut_slice();
        let rhs_slice = rhs.buffer.as_slice();

        for linear_idx in 0..size {
            let idx = contiguous_linear_index_to_nd(linear_idx, &shape, &order);
            let rhs_flat_idx = rhs.calc_index(&idx);
            lhs_slice[linear_idx].add_assign(rhs_slice[rhs_flat_idx]);
        }
    }
}

impl_bin_op!(Add, add);
impl_bin_op!(Sub, sub);
impl_bin_op!(Mul, mul);
impl_bin_op!(Div, div);
impl_bin_op!(Rem, rem);
impl_bin_op!(BitAnd, bitand);
impl_bin_op!(BitOr, bitor);
impl_bin_op!(BitXor, bitxor);
impl_bin_op!(Shl, shl);
impl_bin_op!(Shr, shr);

impl_assign_op!(AddAssign, add_assign);
impl_assign_op!(SubAssign, sub_assign);
impl_assign_op!(MulAssign, mul_assign);
impl_assign_op!(DivAssign, div_assign);
impl_assign_op!(RemAssign, rem_assign);
impl_assign_op!(BitAndAssign, bitand_assign);
impl_assign_op!(BitOrAssign, bitor_assign);
impl_assign_op!(BitXorAssign, bitxor_assign);
impl_assign_op!(ShlAssign, shl_assign);
impl_assign_op!(ShrAssign, shr_assign);

impl_bin_op_scalar!(Add, add);
impl_bin_op_scalar!(Sub, sub);
impl_bin_op_scalar!(Mul, mul);
impl_bin_op_scalar!(Div, div);
impl_bin_op_scalar!(Rem, rem);
impl_bin_op_scalar!(BitAnd, bitand);
impl_bin_op_scalar!(BitOr, bitor);
impl_bin_op_scalar!(BitXor, bitxor);
impl_bin_op_scalar!(Shl, shl);
impl_bin_op_scalar!(Shr, shr);

impl_assign_op_scalar!(AddAssign, add_assign);
impl_assign_op_scalar!(SubAssign, sub_assign);
impl_assign_op_scalar!(MulAssign, mul_assign);
impl_assign_op_scalar!(DivAssign, div_assign);
impl_assign_op_scalar!(RemAssign, rem_assign);
impl_assign_op_scalar!(BitAndAssign, bitand_assign);
impl_assign_op_scalar!(BitOrAssign, bitor_assign);
impl_assign_op_scalar!(BitXorAssign, bitxor_assign);
impl_assign_op_scalar!(ShlAssign, shl_assign);
impl_assign_op_scalar!(ShrAssign, shr_assign);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_binary_ops_use_contiguous_buffers() {
        let lhs = Tensor::from_vec(&[2, 2], None, vec![1, 2, 3, 4]);
        let rhs = Tensor::from_vec(&[2, 2], None, vec![10, 20, 30, 40]);

        let result = &lhs + &rhs;

        assert_eq!(result.shape(), &[2, 2]);
        assert_eq!(result.buffer().as_slice(), &[11, 22, 33, 44]);
    }

    #[test]
    fn tensor_assign_ops_mutate_contiguous_buffer_directly() {
        let mut lhs = Tensor::from_vec(&[2, 2], None, vec![1, 2, 3, 4]);
        let rhs = Tensor::from_vec(&[2, 2], None, vec![10, 20, 30, 40]);

        lhs += &rhs;

        assert_eq!(lhs.buffer().as_slice(), &[11, 22, 33, 44]);
    }

    #[test]
    fn tensor_scalar_ops_keep_tensor_typestate() {
        let mut tensor = Tensor::from_vec(&[2, 2], None, vec![1, 2, 3, 4]);

        tensor *= 2;
        let result = &tensor + 1;

        assert_eq!(tensor.buffer().as_slice(), &[2, 4, 6, 8]);
        assert_eq!(result.buffer().as_slice(), &[3, 5, 7, 9]);
    }

    #[test]
    fn adding_a_view_is_explicit() {
        let mut lhs = Tensor::from_vec(&[2, 2], None, vec![100, 100, 100, 100]);
        let source = Tensor::from_vec(&[2, 3], None, vec![0, 1, 2, 3, 4, 5]);
        let view = source.slice_dim(1, 1, 3);

        lhs.add_assign_view(&view);

        assert_eq!(lhs.buffer().as_slice(), &[101, 102, 104, 105]);
    }

    #[test]
    fn adding_a_broadcasted_view_is_explicit() {
        let mut lhs = Tensor::from_vec(&[2, 3], None, vec![100, 100, 100, 100, 100, 100]);
        let rhs = Tensor::from_vec(&[3], None, vec![1, 2, 3]);
        let view = rhs.broadcast_to(&[2, 3]);

        lhs.add_assign_view(&view);

        assert_eq!(lhs.buffer().as_slice(), &[101, 102, 103, 101, 102, 103]);
    }
}
