//! Integration tests for milestone 3 vector storage.

use semantic_code_dfrr_hnsw::{
    Float32Vectors, NodeId, QuantizedVectors, StoredVectorSlice, VectorStore, VectorStoreError,
    VectorStoreFormat,
};

#[test]
fn p03_m3_10_build_quantized_store_from_dataset() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = vec![
        vec![0.1_f32, 0.2_f32, 0.3_f32],
        vec![-0.3_f32, 0.4_f32, -0.5_f32],
        vec![0.9_f32, -0.7_f32, 0.2_f32],
    ];

    let store = QuantizedVectors::from_f32(&dataset)?;
    let metadata = store.metadata()?;
    assert_eq!(metadata.vector_count, 3);
    assert_eq!(metadata.dimension, 3);
    assert_eq!(metadata.format, VectorStoreFormat::Sq8);

    let mut output = vec![0.0_f32; store.dimension()];
    store.dequantize_into(NodeId::new(1)?, &mut output)?;
    assert_eq!(output.len(), 3);

    let slice = store.vector_slice(NodeId::new(2)?)?;
    let raw = match slice {
        StoredVectorSlice::U8(values) => values,
        StoredVectorSlice::F32(_) => return Err("unexpected f32 slice variant".into()),
    };
    assert_eq!(raw.len(), store.dimension());

    let f32_store = Float32Vectors::from_f32(&dataset)?;
    let mut rebuilt = vec![0.0_f32; f32_store.dimension()];
    f32_store.dequantize_into(NodeId::new(0)?, &mut rebuilt)?;
    assert_eq!(rebuilt, dataset[0]);

    Ok(())
}

#[test]
fn p03_m3_11_invalid_node_access_returns_typed_errors() -> Result<(), Box<dyn std::error::Error>> {
    let store = QuantizedVectors::from_f32(&[vec![0.1_f32, 0.2_f32]])?;
    let result = store.vector_slice(NodeId::new(1)?);

    assert!(matches!(
        result,
        Err(VectorStoreError::InvalidNodeIndex {
            node: 1,
            vector_count: 1
        })
    ));

    Ok(())
}
