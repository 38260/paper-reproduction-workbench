<!-- page 1 -->

# Zero-Shot Image Denoising via Hybrid Prior-Guided Pseudo Sample Generation

## Xiaole Zhao1,3,4

1                1          2            1           1*           1

## , Qingsong Pang, Xiaobo Zhang, Xun Xu, Xun Gong, Yan Yang, Tianrui Li

1Southwest Jiaotong University, China 2 Institute for Infocomm Research, A*STAR, Singapore

3State Key Laboratory of Bridge Intelligent and Green Construction, China

4Manufacturing Industry Chain Collaboration Industrial Software Key Laboratory of Sichuan Province

zxlat ion@f oxmail.com pqs@my.swjt u.edu.cn xu xun@a-st ar.edu.sg

{zhangxb, xgong, y y ang, t r li}@swjt u.edu.cn

| Abstract | 33<br>Mem: 3906M<br>Param: 150K<br>32 | 40<br>31.64<br>35 |
| --- | --- | --- |
| Zero-shotimagedenoisinghasgainedprominenceinrecent | 30.98<br>31<br>30.36<br>30.11        30.01<br>30 | 30 |
| years,asitinherently reliesontheintrinsicpriorsofimages | 29        28.73 | 25 |
| rather than learning from external data.Nevertheless,most | 28 | 20 |
| existing methods either fail to fully exploit global priors,or | PSNR (dB)<br>Mem: 1214M<br>27   Param: 2200K        Mem: 966M<br>Param: 1000K | 15<br>Mem: 790M |
| do not properly  preserve the fine-grained details governed | 26<br>Mem: 326M      Mem: 334M | Param: 126K  10 |
| by local priors.In this work,we propose a novel framework | Param: 22K      Param: 22K<br>25 | 5 |

Peak Memory Usage (100MB)

of pseudo sample generation for zero-shot denoising guided by local and global image priors. Specifically, we propose a well-crafted down-sampler based on gradient merging and grouping within a small window to generate down-sampled samples by exploiting spatial locality. Meanwhile, a global random sampler conditioned on a Gaussian distribution is devised to incorporate the nonlocal self-similarity of nat ural images. These two samplers build a new paradigm of pseudo sample generation powered by both local and global priors, which is termed as Zero-Shot Hybrid Prior-guided Denoising (ZS-HPD). Considering that noise is more likely to affect high-frequency details, we also present a simple yet effective loss that works in the Fourier domain and applies discriminative weights to distinct spectral bands. Numerous experiments on benchmark datasets have demonstrated the superiority of our ZS-HPD over existing advanced methods. The code of our ZS-HPD will be available at here.

## 1. Introduction

Image denoising is a classic task in computer vision, which aims to restore a clean image from its noisy version. While supervised learning methods [8, 15, 17, 25, 40] have shown excellent performance, their prevalence largely depends on the availability of large-scale paired datasets, which consist of noisy and corresponding noise-free images. However, in general, it is costly or impractical to obtain exactly matched sample pairs in real-world scenarios, e.g., medical imaging

*Corresponding author

Figure 1. The compromises between denoising performance and overhead of existing zero-shot methods on McMaster18 [42] with Poisson noise (λ = 50). The diameters of these circles indicate the scale of network parameters.

and astronomical photography, where the ground truth may not exist or be hard to acquire. While self-supervised and unsupervised approaches [4, 14, 18, 22, 23, 35, 39] can ease this issue effectively, they still subject to some considerable limitations. For example, they typically require substantial noisy instances for training, and often struggle to generalize to unseen noise patterns.

To this end, zero-shot denoising approaches [5, 24, 26,28, 29, 33] have emerged to alleviate the reliance on training samples and enhance the compatibility with various noises. Since these methods rely solely on a single image, they can offer better versatility and flexibility in practical application and deployment. While considerable progresses have been made in this category of methods, and representative works such as Noise2Fast [24], ZS-N2M [26], Self2Self [33], and ZS-N2N [29] have been successively proposed, they are still facing with some vital challenges. For example, Self2Self [33] achieved impressive denoising results, but at the cost of prohibitive computational complexity. In reverse, ZS-N2N [29] supports rapid training and inference, but often suffers from substantial performance degradation. Other methods also fail to stride a good compromise between performance and overhead, which is unsuitable for real-world scenarios.

<!-- footer
226	48
-->

<!-- image: page 1, image/png -->

24

0

DIP Self2Self ZS-N2N ZS-N2M Pixel2Pixel ZS-HPD

<!-- image: page 1, image/png -->

<!-- image: page 1, image/png -->

This CVPR paper is the Open Access version, provided by the Computer Vision Foundation.

Except for this watermark, it is identical to the accepted version;

the final published version of the proceedings is available on IEEE Xplore.

<!-- figure: 1 shape(s), page 1 -->

<!-- figure: 2 shape(s), page 1 -->

<!-- page 2 -->

Local-Prior Guided

Down-Sampler

<!-- image: page 2 -->

<!-- image: page 2 -->

Denoising Network

Spectral Weighted

Loss (SWL)

Noisy

<!-- image: page 2 -->

<!-- image: page 2, image/png -->

Pixel Bank

Random Sampler

Global-Prior Guided	Division

Denoising Network

(a) Overall Framework of ZS-HPD

Figure 2. The overall architecture of our ZS-HPD. We designed a local-prior guided down-sampler (Sd) and a global-prior guided random sampler (Sr) to generate pseudo samples for network training, which is conducted by minimizing the spectral weighted loss (SWL). Fθ(·) denotes the denoising network with parameters θ. MLF and MHF imply the binarized masks for LF and HF frequency bands, respectively.

Natural images often contain a mass of prior information that can be used for various vision tasks. Two widespread priors are the spatial locality and non-local self-similarity (NLSS) of natural images:

• Spatial Locality: Adjacent image pixels typically exhibit remarkable intensity coherence, while distant pixel pairs maintain only marginal statistical dependence. — P1

• Non-Local Self-Similarity: Recurrent image patches or visual patterns with high similarity are likely to reappear at disparate image locations.

— P2 There is also a multi-scale version of P2, i.e., small patches or visual patterns within an image tend to repeat at multiple scales. Most zero-shot denoising methods implicitly exploit these priors, e.g., Noise2Fast [24], ZS-N2M [26], Self2Self [33], and ZS-N2N [29] utilize P1 to generate down-sampled training samples, and Pixel2Pixel [28] builds a pixel bank based on P2, which is used to produce pseudo samples for model training. However, these approaches still face issues like low sample quality, inadequate usage of either local or global priors, and overlook of coupling them. These issues will become particularly adverse when handling real-world noise, which typically exhibits complex spatial correlations and contradicts the basic assumption of local independence underlying many methods.

In this work, we attempt to solve the above problems via improving and bonding the exploration of P1 and P2, which contributes to building a hybrid prior-guided framework of pseudo sample generation for zero-shot denoising. We first devise a down-sampler (Sd) based on gradient merging and grouping within a local region. It constructs down-sampled training pairs through sampling the original input according to the magnitude of composite gradients that are computed over the local region. This is beneficial to ensure the fidelity of training samples and avoid blurring and artifacts caused by interpolation or plain sampling [24, 29]. Meanwhile, it incorporates P1 more adequately and enables the model to sustain informative fine-grained textures and details. On the other hand, we develop a global random sampler (Sr) that

searches for candidate pixels similar to anchor pixels across the entire input, conditioned on a Gaussian distribution. The core insight of our method is that an effective and efficient search for candidate pixels should take into account both P1 and P2 of the image. The workflow of our Sr is similar to that of Pixel2Pixel [28], but it excels in grabbing long-range dependencies by searching in a broader range. Moreover, it statistically prioritizes proximal pixels, following the spatial locality more closely. Consequently, our method achieves a better balance between denoising performance and cost, as demonstrated in Fig. 1. Both samplers cooperatively exploit P1 and P2 to effectuate our framework of Zero-Shot Hybrid Prior-guided Denoising (ZS-HPD).

Furthermore, inspired by the intuition that noise is more likely to contaminate the high-frequency (HF) components of images, we also introduce a simple yet effective spectral weighted loss (SWL) for zero-shot denoising, which divides image spectrum into low-frequency (LF) and HF bands with different weights and encourages the model to treat different spectral information discriminatingly. In short, the primary contributions of this work are as follows:

• We propose a novel zero-shot image denoising framework that achieves excellent performance. It is empowered by an effective strategy of pseudo sample generation, which synergistically explores P1 and P2 of natural images.

• We develop a down-sampler (Sd) to generate down-scaled training pairs based on P1-guided gradient manipulations within a local region, which helps to preserve the spatial locality of pseudo instances.

• We propose a global random sampler (Sr) that constructs pseudo instances by searching throughout the entire input with a Gaussian constraint, thereby excelling at capturing long-range dependencies while remaining high efficiency.

• By observing how noise affects the frequency bands of an image, we also introduce a simple yet effective spectral weighted loss (SWL) that empowers the model to handle frequency information distinctively.

<!-- footer
226	49
-->

<!-- image: page 2 -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2 -->

<!-- image: page 2, image/png -->

Spectrum

FFT 	Division

FFT	Spectrum

(b) Computation of SWL

<!-- image: page 2, image/png -->

<!-- image: page 2 -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- image: page 2, image/png -->

<!-- figure: 4 shape(s), page 2 -->

<!-- figure: 4 shape(s), page 2 -->

<!-- figure: 4 shape(s), page 2 -->

<!-- figure: 4 shape(s), page 2 -->

<!-- figure: 3 shape(s), page 2 -->

<!-- page 3 -->

| 1 | 2 | 3 | 4 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 4 | 2 | 1 | 3 | 4 | 2 | 1 |
| 2 | 3 | 4 | 1 | 2 | 3 | 4 | 1 |
| 4 | 1 | 2 | 3 | 4 | 1 | 2 | 3 |

Figure 3. The diagram of our Sd. We opt to aggregate gradients similar to SIFT [27], as shown in (b) ∼ (d). Darker hexagon colors in (e) and (f) indicate higher gradient magnitudes. The generated samples are grouped as (xℓ, yℓ) and (xℏ, yℏ).

Probability distribution

and Barnes [2] proposed a blind image denoising network (RIDNet) by using a modular architecture. Recently, Zhou

et al. [45] designed a lightweight transformer (LIDFormer) by leveraging a triple multi-dconv head transposed attention

| of 𝑀sampling points |  |  |  |
| --- | --- | --- | --- |
| (a) Input Noisy | (b) Y Channel | (c) Gaussian | (d) Top-K |
| <!-- image --><br><!-- image --><br><!-- image --><br><!-- image --> | <!-- image --><br><!-- image --> | ⋯<br><!-- image --><br><!-- image --><br><!-- image --> | ⋯<br><!-- image --><br><!-- image --><br><!-- image --><br><!-- image --><br><!-- image --> |
|  |  | ⋯     ⋯<br><!-- image --> |  |
| (g) Candidates | (f) Pixel Bank (All Positions)<br><!-- image --> | (e) Similar | Pixels |

(TMDTA). Zhang et al. [43] adopted implicit Euler scheme

from the perspective of feature memory and then presented

a novel IMSNet. While Noise2Noise [23] provided a viable paradigm that does not require clean images for supervision

<!-- image: page 3, image/png -->

<!-- image: page 3, image/png -->

learning, it also faces problems related to data dependence

and model generalization.

### 2.2. Self-Supervised Image Denoising

<!-- image: page 3 -->

<!-- image: page 3 -->

Figure 4. The diagram of our global random sampling conditioned on Gaussian distribution. We sample candidate pixels throughout the entire image, rather than a complete sampling within a local area (e.g., 40×40) as in Pixel2Pixel [28].

Numerous experiments on benchmark datasets and various types of noise (artificial, real-world, and microscopy) have demonstrated the superiority of the proposed ZS-HPD over existing advanced methods for zero-shot image denoising.

## 2. Related Work

### 2.1. Supervised Image Denoising

The early exploration of using deep neural networks to deal with the supervised denoising task can be traced back to the work of Jain and Seung [16], whereas the methods based on modern deep learning become popular as the advent of DnCNN [40], which proved the extraordinary potential of convolutional neural networks (CNNs) with residual learn ing [12]. For instance, Zhang et al. [41] devised a FFDNet that works on down-sampled images and achieves a good balance between model efficiency and performance. Anwar

Self-supervised denoising has established itself as a feasible and effective paradigm to overcome the defect of supervised denoising methods. A representative type of self-supervised methods involves blind-spot networks, such as Noise2Void [21], Noise2Score [19], Noise2Inverse [13], Noisier2Noise [31], Noise2Same [37], DBSN [36], Noise2Self [3], as well as Neighbor2Neighbor [14]. These models usually perform well on synthetic noise that satisfies the assumption of pixel independence, yet have difficulty handling real-world noise with explicit spatial relevance. To this end, some methods specifically for real-world noise have been developed, like SDAP [32], NeCA [11], LG-BPN [35] etc. However, they are only effective in specific scenarios, and can hardly gen eralize to unseen noise patterns. Recent test-time adaptation (TTA) [30] can partially ease this issue, but it is also hard to adapt to distinct noise with large distribution deviations.

### 2.3. Zero-Shot Image Denoising

Zero-shot methods require no external data for training and perform denoising by exclusively utilizing the information within the noisy image itself. A representative contribution that behaves in this manner is BM3D [6] and DIP [7], which demonstrate that a CNN model can serve as a powerful prior for image restoration. Some subsequent works [24, 26, 29]

<!-- footer
226	50
-->

<!-- image: page 3, image/png -->

(a) Input Noisy (b) Sobel Gradient (c) Merging

(d) Aggregating

(e) Sorting

(f) Grouping

Decimated	Decimated	Decimated	Decimated

Sample	Sample	Sample	Sample

1 	2 	3 	4

<!-- image: page 3 -->

<!-- image: page 3 -->

<!-- image: page 3 -->

<!-- image: page 3 -->

<!-- image: page 3 -->

<!-- image: page 3, image/png -->

<!-- image: page 3 -->

<!-- image: page 3 -->

<!-- image: page 3, image/png -->

<!-- image: page 3, image/png -->

<!-- figure: 32 shape(s), page 3 -->

<!-- figure: 30 shape(s), page 3 -->

<!-- figure: 1 shape(s), page 3 -->

<!-- figure: 1 shape(s), page 3 -->

<!-- page 4 -->

P e a r s o n C o r r e la t io n C o e f f ic ie n t (P C C)

P e a r s o n C o r r e la t io n C o e f f ic ie n t (P C C)

Figure 5. Compared to Pixel2Pixel [28], our Sr can consistently produce pseudo samples with lower spatial correlation, indicating its superior capability to weaken the spatial correlation of noise.

generate down-sampled training pairs with fixed sampling patterns, constraining the full exploration of P1. Recently, a prominent work for zero-shot image denoising, Pixel2Pixel [28], has been presented. It uses NLSS (P2) to construct a pixel-wise candidate bank for each pixel in the input noisy image. However, it exhaustively searches for image patches centered around candidate pixels, which inevitably incurs substantial computational overhead although the search is confined to a local window. More importantly, the restricted window size inherently limits the thorough exploration of P2, resulting in suboptimal pixel banks. MASH [5] adopts a shuffling technique to reduce the local correlation of noise and effectively attenuates the spatial correlations of noise while conferring the network with the capability to capture long-range dependencies.

The overall framework of the proposed ZS-HPD is depicted in Fig. 2 and more details for our samplers can be found in the supplementary materials. Given a noisy image x, our goal is to generate paired samples from it itself to train a de noising network that can output a clean counterpart y when the noisy x is taken as input. The noisy image is first fed into the local prior-guided down-sampler Sd, which gen erates down-sampled training pairs by sorting and group ing aggregated gradients within a local neighborhood of each pixel in x. Since the sorting and grouping are per formed within 2×2 windows, the proposed Sd yields two pairs of samples, i.e., (xℓ, yℓ) and (xℏ, yℏ), where ℓ stands for smaller gradients and ℏ for larger ones.

Simultaneously, the global prior-guided random sampler Sr takes x as input and builds a pixel bank, from which we draw samples (xp, y p) for network training, where p means that they are derived from the pixel bank. SWL is calculated by taking the LF and HF components of network

M a g n it u d e (L o g)

M a g n it u d e (L o g)

M a g n it u d e (L o g)

M a g n it u d e (L o g)

M a g n it u d e (L o g)

M a g n it u d e (L o g)

Figure 6. The spectra of the corresponding images are shown when an image from Kodak24 [10] is corrupted by a Gaussian noise with σ = 25 (top) and a Poisson noise with λ = 25 (bottom).

output and prediction target discriminatingly. It is worth noting that for down-sampled samples, we also take their inverted pairs (swapping input and target) for model train ing, namely, (yℓ, xℓ) and (yℏ, xℏ). However, due to the sufficient sample space of (xp, y p), it is unnecessary to per form an inversion. Besides, xp and y p have the same spatial scale as x, which will compromise certain efficiency with out significant performance boosting.

The overall workflow of the proposed Sd is demonstrated in Fig. 3. Given a noisy input x ∈ Rh×w×c, where h, w and c stand for the height, width and channels of x, we first compute its Sobel gradients as following:

\mathbf {G}_\text {hor}(\mathbf {x}) = \mathbf {x} \ast \mathbf {S}_\text {hor},\ \ \ \ \mathbf {G}_\text {ver}(\mathbf {x}) = \mathbf {x} \ast \mathbf {S}_\text {ver}, 	(1)

where ∗ denotes the operation of convolution, and Shor and Sver imply the Sobel operators in the horizontal and vertical directions, respectively. To mitigate the impact of noise on pixel-wise gradients and effectively use P1 to guide sample generation, we also aggregate gradient information within a k × k window centered on each pixel. This is equivalent to convolving the gradient maps Ghor(x) and Gver(x) with a k × k kernel of all ones, using a stride of 1 and padding of ⌊k/2⌋. Afterwards, the aggregated gradients are averaged over the window, which gives locally averaged gradients:

\bar {\mathbf {G}_\text {hor}(\mathbf {x}) &= \frac {\mathbf {G}_\text {hor}(\mathbf {x}) \ast \mathbb {I}_{k \times k}{k^2}, \ \bar {\mathbf {G}_\text {ver}(\mathbf {x}) &= \frac {\mathbf {G}_\text {ver}(\mathbf {x}) \ast \mathbb {I}_{k \times k}{k^2},

where Ik×k means the convolutional kernel of all ones. This process is shown in Fig. 3(b) 7→ (d) and can be equivalently implemented through a k × k average pooling with a stride of 1. In Fig. 3(b), we present a simple schematic diagram with k =3, but it can be different in implementation (such

<!-- footer
226	51
-->

<!-- image: page 4, image/png -->

1.0

1.0

Real Noise

Real Noise

0.9

Pixel2Pixel (Pseudo 1) 0.9

Pixel2Pixel (Pseudo 2)

ZS-HPD (Pseudo 1)

ZS-HPD (Pseudo 2)

0.8	0.8 0.7	0.7 0.6	0.6 0.5	0.5 0.4	0.4 0.3	0.3 0.2	0.2 0.1	0.1 0.0	0.0

0 1 2 3 4 5 6 0 1 2 3 4 5 6

Distance (d)

Distance (d)

(a) Pseudo Sample 1

(b) Pseudo Sample 2

3. Methodology

3.1. Overall Framework

7

7

6

6

6

4

2

0

0 64 128  128 64  0 64 128  128 64  0 64 128  128 64

192 256256192

192 256256192

192 256256192

(a) Clean Image (b) Gaussian Noise (c) Corrupted Image

7

7

6

6

6

4

2

0

0 64 128  128 64  0 64 128  128 64  0 64 128  128 64

192 256256192

192 256256192

192 256256192

(d) Clean Image (e) Poisson Noise (f) Corrupted Image

3.2. Local Prior-Guided Down-Sampling

(3)

<!-- image: page 4, image/png -->

5

5

4

4

3

3

2

2

0 1

0

<!-- image: page 4, image/png -->

5

5

4

4

3

3

2

2

0

0

<!-- page 5 -->

Table 1. Quantitative results for Gaussian noise on Kodak24 [10] and McMaster18 [42]. The first-best and second-best PSNR and SSIM results are highlighted in red and blue, respectively. † indicates that the reported results are based on our re-implementation.

| Methods | Annual | σ<br>known? | σ =10 | Kodak24 [10]<br>σ =25 | σ =50 | σ =10 | McMaster18 [42]<br>σ =25 | σ =50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DnCNN[40] | TIP18 | yes | 36.26/0.9414 | 31.53/0.8750 | 28.16/0.7932 | 36.30/0.9034 | 31.85/0.852628.44/0.7675 |  |
| NB2NB[14] | CVPR21 | yes | 35.81/0.9325 | 29.70/0.8667 | 28.45/0.7496 | 36.06/0.9168 | 30.36/0.867928.97/0.7631 |  |
| TTT-MIM[30] | ECCV24 | no | 32.88/  N/A | 29.67/  N/A | 23.97/  N/A | 32.82/  N/A | 29.80/  N/A      24.01/  N/A |  |
| DIP[7] | CVPR18 | no | 32.28/0.8952 | 27.38/0.7825 | 23.95/0.627 | 33.07/0.9005 | 27.61/0.775623.03/0.6281 |  |
| Self2Self[33] | CVPR20 | no | 29.54/0.8737 | 28.39/0.8025 | 26.22/0.6970 | 30.78/0.8729 | 28.71/0.7853    25.03/0.6616 |  |
| Self2Self*[33] | CVPR20 | no | 26.93/0.7715 | 26.29/0.7203 | 24.83/0.6521 | 27.64/0.8143 | 26.48/0.758623.79/0.6582 |  |
| ZS-N2N[29] | CVPR23 | no | 33.69/0.9103 | 29.07/0.7924 | 24.81/0.6294 | 34.21/0.9053 | 28.80/0.767524.02/0.6026 |  |
| ZS-N2M†[26] | AAAI25 | no | 31.72/0.8997 | 29.01/0.7751 | 25.10/0.6320 | 32.98/0.8851 | 28.32/0.788624.34/0.6454 |  |
| Pixel2Pixel[28] | TPAMI25 | no | 32.71/0.9062 | 29.31/0.8182 | 26.26/0.7185 | 33.88/0.9157 | 29.50/0.781924.53/0.6610 |  |
| ZS-HPD(Ours) | / | no | 33.57/0.9174 | 29.88/0.8376 | 26.36/0.7332 | 34.39/0.9203 | 29.85/0.8200    25.10/0.6959 |  |

Category

Non-ZS

ZS

Table 2. Quantitative results for Poisson noise on Kodak24 [10] and McMaster18 [42]. The first-best and second-best PSNR and SSIM results are highlighted in red and blue, respectively. * implies running the Self2Self with a single network.

| Methods | Annual | λ<br>known? | λ =50 | Kodak24 [10]<br>λ =25 | λ =10 | λ =50 | McMaster18[42]<br>λ =25 | λ =10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DnCNN[40] | TIP18 | yes | 31.85/0.8754 | 30.13/0.8265 | 27.89/0.7636 | 32.65/0.9070 | 30.97/0.884528.63/0.7885 |  |
| NB2NB[14] | CVPR21 | yes | 31.87/0.8428 | 30.28/0.8351 | 28.30/0.7578 | 32.87/0.9093 | 31.33/0.910929.30/0.7952 |  |
| TTT-MIM[30] | ECCV24 | no | 22.65/  N/A | 19.95/  N/A | 16.57/  N/A | 23.37/  N/A | 20.60/  N/A      17.48/  N/A |  |
| DIP[7] | CVPR18 | no | 27.51/0.7696 | 25.84/0.7012 | 23.81/0.6246 | 28.73/0.8194 | 27.37/0.785624.67/0.6829 |  |
| Self2Self[33] | CVPR20 | no | 28.89/0.7960 | 28.31/0.7867 | 27.29/0.7323 | 30.11/0.8314 | 29.40/0.839427.71/0.7469 |  |
| Self2Self*[33] | CVPR20 | no | 26.75/0.7781 | 26.40/0.7583 | 25.63/0.6603 | 27.55/0.7975 | 27.24/0.758526.39/0.7188 |  |
| ZS-N2N[29] | CVPR23 | no | 29.45/0.8144 | 27.49/0.7465 | 24.92/0.6265 | 30.36/0.8531 | 28.41/0.798325.75/0.7012 |  |
| ZS-N2M†[26] | AAAI25 | no | 29.07/0.8324 | 27.82/0.7578 | 25.57/0.6539 | 30.01/0.8631 | 28.66/0.830326.72/0.7506 |  |
| Pixel2Pixel[28] | TPAMI25 | no | 29.59/0.8232 | 28.37/0.7934 | 26.66/0.7185 | 30.98/0.8811 | 29.71/0.8469    27.79/0.7750 |  |
| ZS-HPD(Ours) | / | no | 30.12/0.8506 | 28.82/0.8054 | 26.76/0.7587 | 31.64/0.8954 | 30.20/0.8668    27.93/0.8114 |  |

Category

Non-ZS

ZS

as 5 or 7). Finally, a magnitude map of aggregated gradients can be obtained by:

\mathbf {G}(\mathbf {x}) = \sqrt {\bar {\mathbf {G}_\text {hor}^2(\mathbf {x}) + \bar {\mathbf {G}_\text {ver}^2(\mathbf {x})},

(4)

which is utilized to guide our Sd to generate down-sampled samples. Specifically, we sort the elements of G(x) within 2 × 2 windows, as shown in Fig. 3(e), where the numbers 1 to 4 indicate the ranking of magnitudes (1 for lowest, 4 for highest). The elements are then paired through grouping the entries with lower (1&2) and higher (3&4) magnitudes, as illustrated in Fig. 3(f). Finally, we sample the input image x at the positions of 1 and 2 to obtain (xℓ, yℓ), and at the positions of 3 and 4 to constitute (xℏ, yℏ).

The motivation behind our low-low and high-high pair ing of gradient magnitudes is that the potential signals of image patches (i.e., the neighborhoods used to aggregate gradients) with high gradients may have essentially dif ferent statistical distributions from those of low-gradient patches. This might be more in line with the assumption of consistent underlying signal in Noise2Noise [23].

### 3.3. Global Prior-Guided Random Sampling

The proposed global prior-guided random sampler performs similar to Pixel2Pixel [28], but the prior-guided sampling is essentially different. Given a noisy input x, we are devoted to generating a pixel bank Bp ∈ Rh×w×c×K by thoroughly exploring P1 and P2, where K stands for the number of the most similar candidates for each pixel of x. This process involves three main steps: pixel-wise representation, global sampling, and selection of top-K candidates for each pixel.

Pixel-wise Representation: For each pixel in x, we need to find K candidates to construct Bp. Therefore, we first have to determine how to represent a pixel. According to the P2 (NLSS) of natural images, the common practice is to extract a neighborhood centered at it as the representation [9, 28]. But we do not operate directly on x, instead, we represent pixels using the l × l patches extracted from the luminance component of x, i.e., the Y channel of the YCbCr color space, as illustrated in Fig. 4(b). We use Nl(u, v) to denote the neighborhood centered at the pixel x(u, v), where 1 ≤ u ≤ h, 1 ≤ v ≤ w. In this way, we can alleviate the impact of color variations on robust similarity measurement while reducing computational overhead to a certain degree.

Global Sampling Conditioned on a Gaussian: For a pixel p0 = (u0,v0), Pixel2Pixel [28] identifies candidate pixels via an exhaustive sampling strategy within a small window centered on it, inevitably constraining the exploration of P2 by limiting the sampling scope. At the same time, it will incur prohibitive computational overhead as the size of the sampling window increases.

To overcome these drawbacks, we introduce a simple yet effective solution conditioned on a Gaussian. For the anchor pixel p0 = (u0,v0) and its neighborhood Nl(u0,v0), we first relax the spatial constraint on sampling to enable global exploration across the entire image. This indicates that to obtain a candidate set C(p0) = {p1, p2,...,p M} for pixel p0, the coordinates pi = (ui,vi) should satisfy:

1 \leq u_i \leq h,\ \ \ 1 \leq v_i \leq w\ \ \ \text {for all}\ \ \ 1 \leq i \leq M, 	(5)

<!-- footer
226	52
-->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 3 shape(s), page 5 -->

<!-- figure: 3 shape(s), page 5 -->

<!-- figure: 3 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- figure: 1 shape(s), page 5 -->

<!-- page 6 -->

Table 3. Denoising results on real-world noise. Three benchmark datasets (PolyU [38], SIDD [1] and FMD [44]) are evaluated. The first-best and second-best PSNR and SSIM results are highlighted in red and blue, respectively.

| Datasets | BM3D [6] | DIP [7] | Self2Self [33] | ZS-N2N [29] | MASH [5] | Pixel2Pixel [28] | ZS-HPD(Ours) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PolyU[38] | 34.66/0.9132 | 34.75/0.9467 | 35.97/0.9479 | 35.17/0.9117 | 31.97/0.8934 | 36.11/0.9418 | 36.24/0.9504 |
| SIDD[1] | 32.98/0.8235 | 33.44/0.8688 | 33.11/0.8557 | 29.90/0.7627 | 33.58/0.8639 | 34.34/0.8700 | 35.57/0.8705 |
| FMD[44] | 30.29/0.7663 | 29.22/0.7789 | 27.59/0.7589 | 31.04/0.7461 | 32.25/0.8093 | 32.34/0.8096 | 32.54/0.8301 |

where h and w stand for the height and width of the original image, respectively. On the other hand, pi should adhere to the spatial locality (P1) of images, that is, a pixel closer to p0 should be more closely related to p0, and therefore more likely to be a candidate. As shown in Fig. 4(b) and (c), we impose a Gaussian prior on C, enforcing that the sampling probability of each candidate pi decays exponentially with its Euclidean distance to p0:

p(\mathbf {p}_i) = \frac {1}{2\pi \sigma _G^2} \exp \left (-\frac {\|\mathbf {p}_i - \mathbf {p}_0\|^2}{2\sigma _G^2}\right ), (6)

where pi ∈C(p0), and σG is the standard deviation of the Gaussian, which controls the spatial decay. Our strategy prioritizes pixels adjacent to p0, while the global support ensures that distant but similar patterns can also be sampled. Top-K Candidate Selection: The correlation between each candidate pixel pi and the anchor pixel p0 is evaluated via computing the L1 distance over their neighborhoods:

D(\mathbf {p}_0, \mathbf {p}_i) = |\mathbf {N}_{l}(u_i, v_i) - \mathbf {N}_{l}(u_0, v_0)|_1.

(7)

Subsequently, we choose K candidates with the smallest L1 distances as the similar pixels of p0, denoted as S(p0) = {p˜1, p˜2,...,p˜K}, as depicted in Fig. 4(b). Therefore, the K pixels at position p0 of Bp are sourced from the K pixels in x located at S(p0), as shown in Fig. 4(d) ∼ (f). In the noisy x, repeating the above process for pixels will provide us with the entire pixel bank Bp. The pixel bank Bp is con structed once at the beginning of the training for each image to ensure efficiency. It is not re-sampled during iterations.

As can be seen from Fig. 4(b) and (d), the candidates we sampled are not confined to a small window but extend to a broader yet still adjacent region of p0, which is distinctly different from Pixel2Pixel [28]. Meanwhile, it can also be seen from Fig. 5 that the pseudo samples generated by our Sr exhibit superior spatial de-correlation of noise compared to those generated by Pixel2Pixel [28]. This further proves that our sampling strategy has better explored P1 and P2.

### 3.4. Spectral Weighted Loss

Observation: The spectrum of natural images often shows a phenomenon where energy is more concentrated in the LF region, while the distribution of noise spectrum is relatively uniform. This results in that in the spectrum space of a noisy image, the LF region is dominated by the spectrum of the clean image while the noise spectrum is submerged, but the

HF region is predominantly governed by the energy of the noise, which obscures that of the noise-free image, as shown in Fig. 6. Therefore, we believe that noise is more likely to have a greater impact on the HF information of the original image, which is also in line with our intuition. Computation: Given a pair of temporary training samples (xt, y t), we generate a clear output via yˆt = Fθ(xt), where Fθ(·) denotes the denoising network with parameters θ, and our SWL is calculated between the spectra of yˆt and the target y t. First, both yˆt and y t are converted into the Fourier domain using the Fast Fourier Transform (FFT). Then, we generate a binarized mask MLF, where all elements within the circle of radius r are 1, and the rest are 0, as illustrated in Fig. 2(b). Therefore, the losses for LF and HF components can be expressed as:

\mathcal {L}_\text {LF} &= | \hat {\mathbf {y}_t \odot \mathcal {M}_\text {LF} - \mathbf {y}_t \odot \mathcal {M}_\text {LF} |_{2}^{2},\ \mathcal {L}_\text {HF} &= |\hat {\mathbf {y}_t \odot \mathcal {M}_\text {HF} - \mathbf {y}_t \odot \mathcal {M}_\text {HF} |_{2}^{2},

(9)

where MHF =1−MLF, and ⊙ stands for the element-wise Hadamard product. The total SWL loss is:

\mathcal {L}_\text {SWL} = \alpha \cdot \mathcal {L}_\text {LF} + \beta \cdot \mathcal {L}_\text {HF}, 	(10)

where α and β are tradeoff parameters for balancing LLF and LHF, and α is expected to be smaller than β.

## 4. Experiments

### 4.1. Implementation Details

Our ZS-HPD employs a simple 8-layer fully convolutional network, where all layers use 3×3 kernels and 48 channels except for the last one. We use the Adam [20] optimizer for network training, running for a total of 1500 iterations. The initial learning rate is set to 10−3 for synthetic noise and 5 × 10−4 for real-world noise. For both cases, it is halved at the 500th and 1000th iterations. For our Sd sampler, the size of local region for aggregating gradients is 5×5 and the local down-sampling is performed in non-overlapping 2×2 tiled windows across the image. For Sr, we set M = 1024 and K = 10 to build the pixel bank, and σG is set to 10 for the Gaussian. The patch size for similarity measurement is 7×7. We also use a normalized radius of 0.2 for spectrum division to compute our SWL, i.e., the radius is 51.2 if the size of images is 256×256. The weights α and β are set to 0.5 and 1.0, respectively. All experiments were conducted with a fixed random seed for reproducibility.

<!-- footer
226	53
-->

<!-- figure: 1 shape(s), page 6 -->

<!-- figure: 1 shape(s), page 6 -->

<!-- page 7 -->

Kodak24 2.png

Noisy

BM3D

DIP

ZS-N2N        ZS-N2M       Pixel2Pixel       ZS-HPD

Ground Truth

19.14/0.1411 32.34/0.7753 27.83/0.5434 30.15/0.6888 31.71/0.7873 32.36/0.7938 32.50/0.8015 PSNR/SSIM

Kodak24 0.png

Noisy

BM3D

DIP

ZS-N2N        ZS-N2M       Pixel2Pixel       ZS-HPD

Ground Truth

18.82/0.1381 32.81/0.8307 25.98/0.4491 30.21/0.6709 31.68/0.7915 32.83/0.8130 33.06/0.8398 PSNR/SSIM

SIDD 30.png

Noisy

BM3D

DIP

ZS-N2N        ZS-N2M       Pixel2Pixel       ZS-HPD

Ground Truth

20.05/0.6933 20.49/0.7311 20.37/0.7071 21.96/0.7602 25.58/0.8815 24.53/0.8517 27.09/0.9190 PSNR/SSIM

Figure 7. Visual results of several compared methods on three testing images from Kodak24 [10] and SIDD-Small [1]. Row#1: Gaussian noise with σ = 50; Row#2: Poisson noise with λ = 10; Row#3: Real-world noise. The first-best and second-best PSNR and SSIM results are highlighted in red and blue, respectively.

Table 4. Ablation study on our Sd and Sr. The PSNR results are collected from Kodak24 [10] with Gaussian noise.

| Gaussian | Pixel2Pixel +Sd | ZS-N2N +Sr | Sd Sr | ZS-HPD |
| --- | --- | --- | --- | --- |
| σ = 10<br>σ = 25<br>σ = 50 | 32.71 32.90<br>29.31 29.54<br>26.26 26.30 | 33.69 33.41<br>29.07 29.61<br>24.81 25.90 | 33.12 33.10<br>29.07 29.49<br>25.13 26.12 | 33.57<br>29.88<br>26.36 |

Table 5. The average running time of different sampling strategies on three benchmark datasets.

| Datasets | Image Size | ZS-N2N Pixel2Pixel | Sd Sr |
| --- | --- | --- | --- |
| Kodak24 [10]<br>McMaster [42]<br>SIDD [1] | 768×512<br>500×500<br>256×256 | <0.1s 12.05s<br><0.1s 7.73s<br><0.1s 2.49s | <0.1s 2.09s<br><0.1s 1.39s<br><0.1s 0.41s |

### 4.2. Datasets and Metrics

Following the convention of previous works [14, 28, 29], we also evaluate our ZS-HPD on three categories of noise, i.e., synthetic noise (Gaussian and Poisson), real-world camera and microscopy noise. As for synthetic noise, we simulate Gaussian (σ = 10, 25, 50) and Poisson (λ = 50, 25, 10) noise on Kodak24 [10] and McMaster18 [42]. We use two benchmark datasets: PolyU40 [38] and SIDD-Small [1] for

real-world noise, and select 48 images from 3 subcategories of FMD [44] for microscopy noise (confocal, two-photon and wide-field). All testing images are centrally cropped to 256×256 for standardized evaluation. The performance of different denoising approaches is mainly evaluated using peak signal-to-noise ratio (PSNR) and structural similarity (SSIM) [34], but we also took into account other metrics such as model parameters, peak memory usage (Fig. 1), as well as sampling time etc.

### 4.3. Noise Reduction Result

Synthetic Noise: Table 1 and Table 2 show the quantitative results of representative denoising methods on Kodak24 and McMaster18 for both Gaussian and Poisson noise. It can be observed that the proposed ZS-HPD achieves state-of-the art performance among zero-shot methods on 11 out of the 12 synthetic noise settings. While traditional methods like BM3D perform strongly on low-level Gaussian noise, our ZS-HPD exhibits superior robustness, especially on Poisson noise and higher levels of Gaussian noise. One exception is the case on Kodak24 with Gaussian noise (σ = 10). On the other hand, our ZS-HPD strikes a superior tradeoff between

<!-- footer
226	54
-->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- image: page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- figure: 1 shape(s), page 7 -->

<!-- page 8 -->

Table 6. Comparison of computational efficiency between distinct methods on Kodak24 [10] (images are cropped to 256×256).

| Metrics | ZS-N2N [29] | Self2Self [33] | Pixel2Pixel [28 | ]   ZS-HPD |
| --- | --- | --- | --- | --- |
| Inference Latency | 14s | 38min | 26s | 28s |
| Peak Memory | 326MB | 966MB | 3902MB | 780MB |
| Network Params | 22K | 1000K | 150K | 126K |

noise reduction and HF information preservation for both Gaussian and Poisson noise, generating visual results closer to the ground truth, as shown in Fig. 7 (Row#1 and Row#2). Real-World Noise: We also evaluate the proposed ZS-HPD on real-world denoising tasks, as shown in Table 3. It can be noted that it still expressively outperforms the advanced Pixel2Pixel [28] and shows a new benchmark for real-world noise removal, which demonstrates the effectiveness of our hybrid prior strategy since the signal dependency and spatial variability of real-world noise impose substantial challenges for precise denoising. The third row of Fig. 7 presents the visual results on one testing image from SIDD [1] corrupted with real-world noise. Our ZS-HPD recovers the corrupted images with higher precision compared to other methods, in virtue of the guidance of hybrid priors.

Computational Efficiency: Computational efficiency is a critical metric for zero-shot methods. To comprehensively evaluate the computational efficiency of these methods, we measure the inference latency, peak memory, and network parameters of the model. Table 6 exhibits that the average inference latency of our ZS-HPD on a 256×256 image is on par with that of Pixel2Pixel [28], which is substantially lower than the prohibitive latency of Self2Self [33]. On the other hand, the peak memory usage of our ZS-HPD is about a quarter of that of Pixel2Pixel [28]. Meanwhile, it also has fewer network parameters. Therefore, our method achieves a superior trade-off between performance and efficiency.

### 4.4. Ablation Studies

Effect of Sd and Sr: We reconfigure Pixel2Pixel [28] and ZS-N2N [29] with our Sd and Sr, and also show the results of our ZS-HPD when Sd and Sr are deployed separately, as exhibited in Table 4. It can be seen that both Sd and Sr can facilitate the performance of ZS-N2N [29] and Pixel2Pixel [28], implying that they are individually effective. On the other hand, the performance of Sd and Sr working alone is not satisfactory, but their synergy significantly promotes the denoising performance, highlighting the critical importance of complementary prior integration.

Sampling Efficiency of Sd and Sr: Table 5 showcases the average running time of distinct sampling methods on three datasets. It can be seen that ZS-N2N [29] and Sd can both enable rapid down-sampling as the procedure is relatively simple and only a small number of pseudo samples need to be generated. Although our Sr searches for candidate pixels in a wider range, it samples sparse positions conditioned on

P S N R (d B)

P S N R (d B)

(a) Gaussian Noise (σ = 25) (b) Gaussian Noise (σ = 50)

Figure 8. Performance trend of our ZS-HPD on Kodak24 [10] with Gaussian noise as M changes from 256 to 4096.

Table 7. Ablation investigation of different losses on Kodak24 [10] with different levels of Gaussian noise.

| Loss Types | α β | σ = 10 σ = 25 σ = 50 |
| --- | --- | --- |
| Spatial MSE | / / | 33.21/0.9154 29.73/0.8406 26.26/0.7312 |
| Spectral MSE<br>Spectral MSE<br>Spectral MSE | 1.0 1.0<br>1.0 0.5<br>0.5 1.0 | 33.49/0.9186 29.79/0.8398 26.28/0.7314<br>33.30/0.9166 29.60/0.8259 26.24/0.7208<br>33.57/0.9233 29.88/0.8417 26.36/0.7336 |

a Gaussian distribution, thus resulting in a faster execution than Pixel2Pixel [28].

Impact of M: We also study the trend of the performance of our ZS-HPD when the number of candidates M changes from 256 to 4096, as shown in Fig. 8. As can be seen, the performance of our ZS-HPD tends to saturate at M = 1024 when σ = 25, and it also reaches a maximum at M = 1024 when σ = 50. Hence, we choose M = 1024 to build the pixel bank Bp regarding the balance between denoising cost and model performance.

Ablation on SWL: Table 7 shows that almost all frequency domain losses surpass the spatial version, with performance degradation occurring when β ≤ α. This demonstrates that a larger weight for HF band helps to mitigate noise-induced HF information loss, as observed in Fig. 6.

## 5. Conclusion

In this work, we present a novel zero-shot image denoising method named ZS-HPD, inspired by a hybrid prior-guided paradigm that cooperatively incorporates the local (P1) and non-local (P2) priors of natural images and promotes us to formulate two innovative samplers (Sd and Sr) for pseudo instance generation. The down-sampler Sd produces down scaled pseudo instances based on the sorting and grouping of gradients aggregated within a local range, ensuring better information aggregation within the samples. Besides, our Sr utilizes P2 to build a high-quality pixel bank Bp without incurring prohibitive computing cost in virtue of Gaussian constrain. Moreover, our SWL loss enables discriminative processing of LF and HF information in the Fourier domain and thus helps to boost denoising performance. Extensive experiments have illustrated the superiority of the proposed ZS-HPD over existing advanced methods.

<!-- footer
226	55
-->

<!-- image: page 8, image/png -->

30 0

.

29.88 29.88 29.90

29.9

29.8

29.7

29.6

29.53

29.5	29.46

29.4

256 512 1024 2048 4096

Candidate Number M

<!-- image: page 8, image/png -->

26 4

.

26.36

26.34

26.30

26.29

26.3

26.2	26.17

26.1

26.0

256 512 1024 2048 4096

Candidate Number M

<!-- page 9 -->

## Acknowledgements

This work was supported partially by Sichuan Science and Technology Program (No. 2026NSFSC0378), and National Natural Science Foundation of China (Nos. 62276218 and 62373263), as well as the Fundamental Research Funds for the Central Universities (No. 2682025GH018).

## References

[1] Abdelrahman Abdelhamed, Stephen Lin, and Michael S. Brown. A high-quality denoising dataset for smartphone cameras. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1692– 1700, 2018. 6, 7, 8

[2] Saeed Anwar and Nick Barnes. Real image denoising with feature attention. In Proceedings of the IEEE/CVF Inter national Conference on Computer Vision, pages 3155–3164,2019. 3

[3] Joshua Batson and Loic Royer. Noise2self: Blind denoising by selfsupervision. In Proceedings of the 36th International Conference on Machine Learning, pages 524–533, 2019. 3 [4] Haoyu Chen, Jinjin Gu, Yihao Liu, Salma Abdel Magid, Chao Dong, Qiong Wang, Hanspeter Pfister, and Lei Zhu. Masked image training for generalizable deep image denois ing. In Proceedings of the IEEE/CVF Conference on Com puter Vision and Pattern Recognition, pages 1692–1703,2021. 1

[5] Hamadi Chihaoui and Paolo Favaro. Masked and shuffled blind spot denoising for real-world images. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pat tern Recognition, pages 3025–3034, 2024. 1, 4, 6

[6] Kostadin Dabov, Alessandro Foi, Vladimir Katkovnik, and Karen Egiazarian. Image denoising by sparse 3-d transform domain collaborative filtering. IEEE Transactions on Image Processing, 16:2080–2095, 2007. 3, 6

[7] Ulyanov Dmitry, Vedaldi Andrea, and Lempitsky Victor. Deep image prior. In Proceedings of the IEEE/CVF Con ference on Computer Vision and Pattern Recognition, pages 9446–9454, 2018. 3, 5, 6

[8] Michael Elad, Bahjat Kawar, and Gregory Vaksman. Im age denoising: The deep learning revolution and beyond—a survey paper. SIAM Journal on Imaging Sciences, 16:1594– 1654, 2023. 1

[9] Shreyas Fadnavis, Joshua Batson, and Eleftherios Gary fallidis. Patch2self: Denoising diffusion mri with self supervised learning. In Advances in Neural Information Pro cessing Systems, pages 16293–16303, 2020. 5

[10] Richard Franzen. Kodak lossless true color image suite. ht t ps://r 0k.us/gr aphics/kodak/, 2010. Ac cessed: 2024-05-27. 4, 5, 7, 8

[11] Zixuan Fu, Lanqing Guo, and Bihan Wen. srgb real noise synthesizing with neighboring correlation-aware noise model. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1683– 1691, 2023. 3

[12] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceed

ings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 770–778, 2016. 3

[13] Allard Adriaan Hendriksen, Danie¨l Maria Pelt, and K. Joost Batenburg. Noise2inverse: Self-supervised deep convolu tional denoising for tomography. IEEE Transactions on Computational Imaging, 6:1320–1335, 2020. 3

[14] Tao Huang, Songjiang Li, Xu Jia, Huchuan Lu, and Jianzhuang Liu. Neighbor2neighbor: Selfsupervised denois ing from single noisy images. IEEE Transactions on Image Processing, 31:4023–4038, 2021. 1, 3, 5, 7

[15] Saeed Izadi, Darren Sutton, and Ghassan Hamarneh. Image denoising in the deep learning era. Artificial Intelligence Re view, 56:5929–5974, 2023. 1

[16] Viren Jain and H. Sebastian Seung. Natural image denoising with convolutional networks. In Advances in Neural Infor mation Processing Systems, pages 769–776, 2008. 3

[17] Bo Jiang, Jinxing Li, Yao Lu, Qing Cai, Huaibo Song, and Guangming Lu. Efficient image denoising using deep learn ing: A brief survey. Information Fusion, 118:103013, 2025.1

[18] Hyunjun Kim and Nam Ik Cho. Apr-rd: Complemental two steps for self-supervised real image denoising. In Proceed ings of the AAAI Conference on Artificial Intelligence, pages 4257–4265, 2025. 1

[19] Kwanyoung Kim and Jong Chul Ye. Noise2score: tweedie’s approach to self-supervised image denoising without clean images. In Advances in Neural Information Processing Sys tems, pages 864–874, 2021. 3

[20] Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In Proceedings of the 3rd Inter national Conference on Learning Representations (ICLR), 2015. 6

[21] Alexander Krull, Tim-Oliver Buchholz, and Florian Jug. Noise2void-learning denoising from single noisy images. In Proceedings of the IEEE/CVF Conference on Computer Vi sion and Pattern Recognition, pages 2124–2132, 2019. 3 [22] Samuli Laine, Tero Karras, Jaakko Lehtinen, and Timo Aila. High-quality self-supervised deep image denoising. In Ad vances in Neural Information Processing Systems, pages 6968–6978, 2019. 1

[23] Jaakko Lehtinen, Jacob Munkberg, Jon Hasselgren, Samuli Laine, Tero Karras, Miika Aittala, and Timo Aila. Noise2noise: Learning image restoration without clean data. In Proceedings of the 35th International Conference on Ma chine Learning, pages 4620–4631, 2018. 1, 3, 5

[24] Jason Lequyer, Reuben Philip, Amit Sharma, Wen-Hsin Hsu, and Laurence Pelletier. A fast blind zero-shot denoiser. Na ture Machine Intelligence, 4:953–963, 2022. 1, 2, 3

[25] Jingyun Liang, Jiezhang Cao, Guolei Sun, Kai Zhang, Luc Van Gool, and Radu Timofte. Swinir: Image restoration using swin transformer. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1833–1844, 2021. 1

[26] Duo Liu, Yiqi Shi, Guoyin Zhang, Sizhao Li, and Liguo Zhang. Zero-shot noise2mean: Gap minimization for effi cient denoising from a single noisy image. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 5406– 5414, 2025. 1, 2, 3, 5

<!-- footer
226	56
-->

<!-- page 10 -->

[27] David G. Lowe. Distinctive image features from scale invariant keypoints. International Journal of Computer Vi sion, 60:91–110, 2004. 3

[28] Qing Ma, Jiang Junjun, Zhou Xiong, Liang Pengwei, Liu Xi anming, and Ma Jiayi. Pixel2pixel: A pixelwise approach for zero-shot single image denoising. IEEE Transactions on Pat tern Analysis and Machine Intelligence, 47(6):4614–4629,2025. 1, 2, 3, 4, 5, 6, 7, 8

[29] Youssef Mansour and Reinhard Heckel. Zero-shot noise2noise: Efficient image denoising without any data. In Proceedings of the IEEE/CVF Conference on Computer Vi sion and Pattern Recognition, pages 14018–14027, 2023. 1,2, 3, 5, 6, 7, 8

[30] Youssef Mansour, Xuyang Zhong, Serdar Caglar, and Rein hard Heckel. Ttt-mim: Testtime training with masked image modeling for denoising distribution shifts. In Proceedings of the European Conference on Computer Vision, pages 341– 357, 2024. 3, 5

[31] Nick Moran, Dan Schmidt, Yu Zhong, and Patrick Coady. Noisier2noise: Learning to denoise from unpaired noisy data. In Proceedings of the IEEE/CVF Conference on Com puter Vision and Pattern Recognition, pages 12064–12072,2020. 3

[32] Yizhong Pan, Xiao Liu, Xiangyu Liao, Yuanzhouhan Cao, and Chao Ren. Random sub-samples generation for self supervised real image denoising. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 12116–12125, 2023. 3

[33] Yuhui Quan, Mingqin Chen, Tongyao Pang, and Hui Ji. Self2self with dropout:learning self-supervised denoising from single image. In Proceedings of the IEEE/CVF Con ference on Computer Vision and Pattern Recognition, pages 1887–1895, 2020. 1, 2, 5, 6, 8

[34] Zhou Wang, Alan Conrad Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Im age Processing, 13(4):600–612, 2004. 7

[35] Zichun Wang, Ying Fu, Ji Liu, and Yulun Zhang. Lg-bpn: Local and global blind-patch network for self-supervised real-world denoising. In Proceedings of the IEEE/CVF Con ference on Computer Vision and Pattern Recognition, pages 18156–18165, 2023. 1, 3

[36] Xiaohe Wu, Ming Liu, Yue Cao, Dongwei Ren, and Wang meng Zuo. Unpaired learning of deep image denoising. In Proceedings of the European Conference on Computer Vi sion, pages 352–368, 2020. 3

[37] Yaochen Xie, Zhengyang Wang, and Shuiwang Ji. Noise2Same: Optimizing a self-supervised bound for image denoising. In Advances in Neural Information Processing Systems, pages 20320–20330, 2020. 3

[38] Jun Xu, Hui Li, Zhetong Liang, David Zhang, and Lei Zhang. Realworld noisy image denoising: A new bench mark. arXiv preprint arXiv:1804.02603, 2018. 6, 7

[39] Jun Xu, Yuan Huang, Ming-Ming Cheng, Li Liu, Fan Zhu, and Zhou Xu. Noisy-as-clean: Learning self-supervised de noising from corrupted image. IEEE Transactions on Image Processing, 29:9316–9329, 2020. 1

[40] Kai Zhang, Wangmeng Zuo, Yunjin Chen, Deyu Meng, and Lei Zhang. Beyond a gaussian denoiser: Residual learning of deep cnn for image denoising. IEEE Transactions on Image Processing, 26:3142–3155, 2017. 1, 3, 5

[41] Kai Zhang, Wangmeng Zuo, and Lei Zhang. FFDNet: To ward a fast and flexible solution for cnn based image de noising. IEEE Transactions on Image Processing, 27:4608– 4622, 2018. 3

[42] Lei Zhang, Xiaolin Wu, Antoni Buades, and Xin Li. Color demosaicking by local directional interpolation and nonlocal adaptive thresholding. Journal of Electronic Imaging, 20: 023016, 2011. 1, 5, 7

[43] Qi Zhang, Yuwei Ding, Weiqi Zhang, Yian Zhu, Bob Zhang, and Jerry Chun-Wei Lin. Implicit multi-scale swin trans former network for image denoising. IEEE Transactions on Consumer Electronics, 71(2):5584–5594, 2025. 3

[44] Yide Zhang, Yinhao Zhu, Evan Nichols, Qingfei Wang, Siyuan Zhang, and Cody Smith. A poisson-gaussian de noising dataset with real fluorescence microscopy images. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 11710–11718, 2019. 6, 7 [45] Yubo Zhou, Jin Lin, Fangchen Ye, Yanyun Qu, and Yuan Xie. Efficient lightweight image denoising with triple atten tion transformer. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 7704–7712, 2024. 3

<!-- footer
2265	7
-->

