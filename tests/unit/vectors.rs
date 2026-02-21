use semantic_code_dfrr_hnsw::{
    Float32Vectors, NodeId, QuantizedVectors, VectorStore, VectorStoreError,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn quantized_vectors_parity_with_f32_input() -> TestResult {
    let input = vec![vec![0.25, 0.5, -0.25], vec![0.0, 0.75, -0.75]];
    let vectors = QuantizedVectors::from_f32(&input)?;
    let mut restored = vec![0.0_f32; vectors.dimension()];

    vectors.dequantize_into(NodeId::new(0)?, &mut restored)?;
    for (index, value) in input[0].iter().copied().enumerate() {
        assert!((value - restored[index]).abs() <= 0.02);
    }

    vectors.dequantize_into(NodeId::new(1)?, &mut restored)?;
    for (index, value) in input[1].iter().copied().enumerate() {
        assert!((value - restored[index]).abs() <= 0.02);
    }

    Ok(())
}

#[test]
fn quantized_vectors_rejects_ragged_dataset_input() {
    let vectors = QuantizedVectors::from_f32(&[vec![1.0, 2.0], vec![3.0]]);
    assert!(matches!(
        vectors,
        Err(VectorStoreError::Quantization { .. })
    ));
}

#[test]
fn quantized_vectors_rejects_add_vector_length_mismatch() {
    let mut vectors = QuantizedVectors::from_f32(&[vec![1.0, 2.0], vec![3.0, 4.0]])
        .unwrap_or_else(|e| panic!("test vectors should build: {e}"));
    let result = vectors.add_vector(&[5.0]);

    assert!(matches!(
        result,
        Err(VectorStoreError::VectorLengthMismatch {
            expected: 2,
            found: 1,
        })
    ));
}

#[test]
fn quantized_vectors_growth_preserves_contiguous_rows() -> TestResult {
    let mut vectors = QuantizedVectors::from_f32(&[vec![0.0, 0.0, 0.0]])?;
    assert_eq!(vectors.vector_count(), 1);
    assert!(vectors.capacity() >= 3);

    let second = vectors.add_vector(&[1.0, 1.0, 1.0])?;
    let third = vectors.add_vector(&[2.0, 2.0, 2.0])?;

    assert_eq!(second.as_u32(), 1);
    assert_eq!(third.as_u32(), 2);
    assert_eq!(vectors.vector_count(), 3);
    assert!(vectors.capacity() >= vectors.vector_count() * vectors.dimension());
    Ok(())
}

#[test]
fn f32_vectors_can_be_dequantized_from_trait() -> TestResult {
    let vectors = Float32Vectors::from_f32(&[vec![1.0, 2.0], vec![3.0, 4.0]])?;
    let mut output = vec![0.0_f32; 2];
    vectors.dequantize_into(NodeId::new(1)?, &mut output)?;

    assert_eq!(output[0], 3.0);
    assert_eq!(output[1], 4.0);
    Ok(())
}
