/// An iterator that generates all valid N-dimensional indices for a given shape.
pub struct NdIndexIterator<'a> {
    shape: &'a [usize],
    current: Vec<usize>,
    done: bool,
}

impl<'a> NdIndexIterator<'a> {
    pub fn new(shape: &'a [usize]) -> Self {
        let done = shape.iter().any(|&s| s == 0);
        Self {
            shape,
            current: vec![0; shape.len()],
            done,
        }
    }
}

impl<'a> Iterator for NdIndexIterator<'a> {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let result = self.current.clone();

        // Increment the index, acting like an N-dimensional odometer
        let mut i = self.shape.len() as isize - 1;
        while i >= 0 {
            let idx = i as usize;
            self.current[idx] += 1;
            if self.current[idx] < self.shape[idx] {
                break; // No carry over needed
            }
            // Carry over to the next dimension
            self.current[idx] = 0;
            i -= 1;
        }

        if i < 0 {
            self.done = true; // Odometer rolled over completely
        }

        Some(result)
    }
}
