use std::sync::Arc;

#[derive(Debug)]
pub struct Buffer<T: Send + Sync> {
    data: Arc<Vec<T>>,
}

impl<T: Send + Sync> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        Self {
            data: Arc::clone(&self.data),
        }
    }
}

impl<T: Send + Sync> From<Vec<T>> for Buffer<T> {
    fn from(value: Vec<T>) -> Self {
        Buffer::new(value)
    }
}

impl<T: Send + Sync> Buffer<T> {
    pub fn new(data: Vec<T>) -> Self {
        Buffer {
            data: Arc::new(data),
        }
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
}

impl<T: Send + Sync + Clone> Buffer<T> {
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        Arc::make_mut(&mut self.data).as_mut_slice()
    }
}
