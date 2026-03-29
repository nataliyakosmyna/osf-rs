/// Basic forward pass test — verify shapes without weights.

use burn::backend::NdArray as B;
use burn::prelude::*;

#[test]
fn test_forward_shapes_vit_base() {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    let cfg = osf_rs::ModelConfig::default();

    let model = osf_rs::model::vit::OsfViT::<B>::new(
        cfg.num_leads,      // 12
        cfg.seq_len,        // 1920
        cfg.patch_size_time, // 64
        cfg.patch_size_ch,  // 4
        cfg.lead_wise,      // 1
        cfg.width,          // 768
        cfg.depth,          // 12
        cfg.mlp_dim,        // 3072
        cfg.heads,          // 12
        cfg.dim_head,       // 64
        &device,
    );

    let x = Tensor::<B, 3>::zeros([1, 12, 1920], &device);
    let (cls, patches) = model.forward_encoding(x);

    // CLS: [B, 1, D], patches: [B, N, D]
    assert_eq!(cls.dims(), [1, 1, 768], "CLS shape should be [1, 1, 768]");
    assert_eq!(patches.dims(), [1, 90, 768], "Patches shape should be [1, 90, 768]");
}

#[test]
fn test_forward_shapes_batch() {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    let cfg = osf_rs::ModelConfig::default();

    let model = osf_rs::model::vit::OsfViT::<B>::new(
        cfg.num_leads, cfg.seq_len, cfg.patch_size_time, cfg.patch_size_ch,
        cfg.lead_wise, cfg.width, cfg.depth, cfg.mlp_dim, cfg.heads, cfg.dim_head,
        &device,
    );

    let x = Tensor::<B, 3>::zeros([4, 12, 1920], &device);
    let (cls, patches) = model.forward_encoding(x);

    assert_eq!(cls.dims(), [4, 1, 768]);
    assert_eq!(patches.dims(), [4, 90, 768]);
}

#[test]
fn test_avg_pool_forward() {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    let cfg = osf_rs::ModelConfig::default();

    let model = osf_rs::model::vit::OsfViT::<B>::new(
        cfg.num_leads, cfg.seq_len, cfg.patch_size_time, cfg.patch_size_ch,
        cfg.lead_wise, cfg.width, cfg.depth, cfg.mlp_dim, cfg.heads, cfg.dim_head,
        &device,
    );

    let x = Tensor::<B, 3>::zeros([2, 12, 1920], &device);
    let out = model.forward_avg_pool(x);

    // mean_dim(1) on [B, N, D] → [B, 1, D]
    assert_eq!(out.dims(), [2, 1, 768]);
}

#[test]
fn test_patch_embed_2d() {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    let pe = osf_rs::model::patch_embed::PatchEmbed::<B>::new(
        12, 768, 64, 4, 1, &device,
    );

    let x = Tensor::<B, 3>::ones([1, 12, 1920], &device);
    let out = pe.forward(x);

    // 2D: Lr=12/4=3, Nt=1920/64=30, N=3*30=90
    assert_eq!(out.dims(), [1, 90, 768]);
}

#[test]
fn test_patch_embed_1d() {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    let pe = osf_rs::model::patch_embed::PatchEmbed::<B>::new(
        12, 768, 64, 12, 0, &device,
    );

    let x = Tensor::<B, 3>::ones([1, 12, 1920], &device);
    let out = pe.forward(x);

    // 1D: Nt=1920/64=30
    assert_eq!(out.dims(), [1, 30, 768]);
}

#[test]
fn test_channel_normalize() {
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;

    let x = Tensor::<B, 3>::from_data(
        TensorData::new(
            vec![1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
            vec![1, 2, 4],
        ),
        &device,
    );

    let normed = osf_rs::channel_wise_normalize(x);
    let [_b, _c, _t] = normed.dims();

    // Each channel should be approximately zero-mean
    let mean = normed.clone().mean_dim(2);
    let mean_vals = mean.into_data().to_vec::<f32>().unwrap();
    for &m in &mean_vals {
        assert!(m.abs() < 1e-5, "channel mean should be ~0, got {m}");
    }
}
