# Guess the Unified Model: How Much Can We Recover from Generated Images?

[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.25254)

[Jasin Cekinmez](https://jasincekinmez.github.io/)\*, Ryo Mitsuhashi\*, [Addison J. Wu](https://addisonwu05.github.io/)\*, [Yida Yin](https://davidyyd.github.io)

\*Equal contribution

<img src="assets/logos/princeton.png" alt="Princeton University" height="44">

Images made by unified multimodal models are now widespread online. We ask how much can be recovered about where such an image came from: given an image, can we tell which unified model generated it? Using images from seven unified models, we train a ConvNeXt classifier to attribute each image to its source model, then test how attribution holds up under corruptions, across content domains, and across prompt languages.

![The same prompt rendered by each of the seven unified models](assets/teaser.png)

---

## Findings

- **Attribution is highly feasible.** With around 20K images per model, the classifier reaches near-perfect accuracy.
- **Corruptions barely help hide the source.** Corruptions (color jitter, noise, blur, resizing, JPEG compression) and structural perturbations (e.g. depth maps, SAM segmentation) have only a modest effect on attribution.
- **Content matters, but is not the main signal.** Cross-domain generalization shows that semantic content contributes to separability without being the dominant signal.
- **Prompt language leaves little trace.** For most models, attributing an image to its prompt language is around chance.

## Models

| Model | Code in this repo |
|---|---|
| [BAGEL](https://github.com/ByteDance-Seed/Bagel) | [`models/BAGEL`](models/BAGEL) |
| [Emu3.5](https://github.com/baaivision/Emu3.5) | [`models/Emu3.5`](models/Emu3.5) |
| [Janus-Pro](https://github.com/deepseek-ai/Janus) | [`models/Janus`](models/Janus) |
| [MMaDA](https://github.com/Gen-Verse/MMaDA) | [`models/MMaDA`](models/MMaDA) |
| [Show-o2](https://github.com/showlab/Show-o) | [`models/show-o2`](models/show-o2) |
| GPT | closed model, no generation code here |
| Gemini | closed model, no generation code here |

## Repository structure

```text
models/                    The five open-source unified models, one folder each. Each is the upstream
                           codebase plus a Hugging Face checkpoint-download script and image-generation
                           scripts modified for this project (images are saved by prompt image_id).
prompts/
  prompts_with_categories.csv    Main prompt set (image_id, category, prompt)
  Domain_cleaned.csv             Domain-labeled prompts for the cross-domain experiments
  cleaned_multilang_prompts/     Prompts in English, Spanish, Japanese, Turkish, and Chinese (en/es/ja/tr/zh.csv)
understand_bias/           ConvNeXt attribution classifier, adapted from understand_bias (see Acknowledgements)
  main.py, dataset.py, engine.py, data_path.py   Modified for the corruption, transformation, and domain experiments
  resize_img.py            New: resizes generated images before training
  visualize_images.py      New: renders corrupted versions of an image
Qwen3/                     Qwen3-VL-8B scripts used to analyze the out-of-domain images
transformation-examples/   Example images for each corruption and transformation
```

## Reproducing

**1. Generate images.** For each open-source model, set up its environment following `models/<model>/README.md`, download the checkpoint (for example `models/BAGEL/download_checkpoint.py` or `models/Emu3.5/model_download.py`), and run its generation script on `prompts/prompts_with_categories.csv`. Some folders include `figure_out_missing_pics.py`, which lists prompts whose image has not been generated yet so a run can be resumed.

**2. Set up the classifier.** Create the environment described in [`understand_bias/INSTALL.md`](understand_bias/INSTALL.md) and resize the images with `understand_bias/resize_img.py`. Then point `IMAGE_ROOTS` in [`understand_bias/data_path.py`](understand_bias/data_path.py) at your image folders (and `BASE_DIR_DOMAIN` / `BASE_DIR_LANG` for the domain and language experiments). The paths committed there are from our cluster.

**3. Train and evaluate the attribution classifier.** For example, with the upstream training recipe and the model names registered in `data_path.py`:

```bash
cd understand_bias
python -m torch.distributed.launch --nproc_per_node=8 main.py \
  --model convnext_tiny --epochs 30 --warmup_epochs 2 \
  --batch_size 128 --lr 1e-3 --update_freq 4 \
  --transformation reference --data_names BAGEL,Emu,Janus,MMaDA,show
```

Corruption runs use `--transformation cj|noise|blur|resize|jpeg_quality` with the matching strength flag (`--cj`, `--noise`, `--blur`, `--shortest_side`, `--jpeg_quality`). Cross-domain runs use `--domain`. See the paper for the exact settings behind each result.

**4. Analyze out-of-domain images.** Run `Qwen3/image_description_by_domain.py --image_dir <images> --save_dir <output>`. The `.sh` files next to it are the SLURM wrappers we used.

## Acknowledgements

The classifier code is built on [understand_bias](https://github.com/boyazeng/understand_bias) (Zeng, Yin & Liu, *Understanding Bias in Large-Scale Visual Datasets*, NeurIPS 2024), which builds on [timm](https://github.com/rwightman/pytorch-image-models) and [ConvNeXt](https://github.com/facebookresearch/ConvNeXt). The generation code comes from the official BAGEL, Emu3.5, Janus, MMaDA, and Show-o repositories and keeps their original licenses inside `models/`.

## Citation

```bibtex
@article{cekinmez2026guess,
  title={Guess the Unified Model: How Much Can We Recover from Generated Images?},
  author={Cekinmez, Jasin and Mitsuhashi, Ryo and Wu, Addison J. and Yin, Yida},
  journal={arXiv preprint arXiv:2605.25254},
  year={2026}
}
```
