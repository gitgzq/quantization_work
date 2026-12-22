# NLIC: Non-uniform Quantization based Learned Image Compression (TCSVT2025)


Please feel free to contact Ziqing Ge (457672408@qq.com) if you have any questions.

## Abstract
In recent years, Learned Image Compression (LIC) has undergone rapid evolution. However, it is worthy noting that most prevalent LIC methodologies still rely on uniform Scalar Quantization (SQ) for latent features. This overlooks the untapped potential of contextual information, which could be leveraged to significantly reduce statistical redundancies. Prior researches have explored Vector Quantization (VQ)'s adaptability to diverse data distributions, yet it introduces significant computational complexity into LIC, hindering its practical implementation. Consequently, in this work, we propose the Contextual Sequential Quantization (CSQ) method, which progressively discretizes the latent features of LIC by harnessing content contextual information and image textural priors. Our proposed CSQ signifies progress in LIC by blending the computational efficiency of SQ with a substantial approach towards the adaptability of VQ. We further propose the Center Compensation Module (CCM) based on the proposed CSQ. This module strategically determines adaptive quantization centers, leading to a direct enhancement of reconstruction quality without compromising the bit-rate. Moreover, it is worth noticing that existing LIC approaches face challenges in leveraging hyper side information to effectively enhance transformations, which is attributed to the entanglement of the hyperprior generation module with the main transformations. Consequently, we propose to decouple the hyperprior module from main transformations, and design the Hyperprior-Assisted Transformation (HAT) unit to feed hyperprior back into main transformations. This further improves the coding performance. By integrating all together the proposed CSQ, CCM, and HAT, our proposed Non-uniform quantization-based LIC (NLIC) method attains state-of-the-art rate-distortion (R-D) performance among existing LIC methodologies.

## Model
`models/tcm.py` includes the model, where `NLIC` is our proposed method. In this file, HAT is used to transform latent representations before and after quantization, CSQ is used for content-adaptive scalar quantization, and CCM is used to compensate the quantized latent.


## Weights and Testing
Download the [four reproduction checkpoints](https://drive.google.com/drive/folders/1y92oKySlbSKTyoFLhUUEBKIn05Y8oBtu)
from Google Drive (Q1–Q4, ordered from low to high bitrate).
They cover two low-rate and two high-rate operating points. To evaluate, put
the checkpoints in `nlic_models/`. The evaluation environment uses CompressAI
1.2.9.

### Kodak Reproduction

We evaluated the four released checkpoints on all 24 Kodak images, estimating
bitrate from entropy-model likelihoods. Q1–Q4 correspond to the first, second,
fifth, and sixth points on the Kodak PSNR curve in Fig. 9 of the paper, in
order of increasing bitrate. We read the paper values from that figure.

| Rate point | Paper bpp | Paper PSNR (dB) | Reproduction bpp | Reproduction PSNR (dB) |
|---|---:|---:|---:|---:|
| Q1 | 0.156000 | 30.000000 | 0.160351 | 30.039672 |
| Q2 | 0.200600 | 30.800000 | 0.202638 | 30.854510 |
| Q3 | 0.636000 | 35.965000 | 0.648115 | 36.031117 |
| Q4 | 0.883000 | 37.895000 | 0.896535 | 37.973999 |

![Kodak PSNR versus bitrate for the four selected paper points and the four reproduction checkpoints](assets/kodak_rd_reproduction.png)

| Interpolation of log bitrate vs. PSNR | BD-rate (reproduction vs. paper) |
|---|---:|
| Cubic polynomial | −0.4186% |
| Piecewise cubic Hermite (PCHIP) | −0.0713% |
| Piecewise linear | +0.2263% |

**The reproduction performs on par with the paper at these four operating points.**
We calculated BD-rate from the unrounded measurements over the common PSNR
range (30.040–37.895 dB). Negative values mean the reproduction uses fewer
bits at equal PSNR. The gap between Q2 and Q3 makes the result sensitive to
interpolation, but all three estimates are within 0.5% of zero.

### Running the evaluation

Put the test images in one directory and select a rate point with `--quality`:

```bash
python eval_nlic.py \
  --dataset [Your dataset directory] \
  --quality 2
```

By default, the bit-rate is computed from entropy-model likelihoods:

```bash
python eval_nlic.py \
  --dataset [Your dataset directory] \
  --quality 2 \
  --rate-estimator likelihood
```

The evaluation script also supports real entropy coding with rANS:

```bash
python eval_nlic.py \
  --dataset [Your dataset directory] \
  --quality 2 \
  --rate-estimator real
```

Running real entropy coding creates `rec_and_bin/` under this repository. The reconstructed images are saved to `rec_and_bin/rec/`, and the generated binary files are saved to `rec_and_bin/bin/`. In this mode, `bpp` is computed from the actual `.bin` file sizes.

## Notes
This repository is a cleaned re-implementation of the model described in our
TCSVT2025 paper. The code was rearranged into a compact evaluation package;
the model structure and core operations follow the paper implementation.
