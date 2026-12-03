from __future__ import annotations

from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "models" / "LTX-Video"


def patch_file(path: Path, marker: str, replacements: list[tuple[str, str]]) -> None:
    source = path.read_text(encoding="utf-8")
    if marker in source:
        return
    for old, new in replacements:
        count = source.count(old)
        if count != 1:
            raise RuntimeError(f"Không tìm thấy đúng một đoạn cần vá trong {path}: {old[:100]!r} (count={count})")
        source = source.replace(old, new, 1)
    path.write_text(source, encoding="utf-8")
    print(f"Đã bật CPU FP16 offload cho {path.relative_to(REPO)}", flush=True)


patch_file(
    REPO / "ltx_video" / "inference.py",
    "# LOCAL LOW-VRAM: keep the T5 text encoder on CPU for small GPUs.",
    [
        (
            "def create_ltx_video_pipeline(\n"
            "    ckpt_path: str,\n"
            "    precision: str,\n"
            "    text_encoder_model_name_or_path: str,\n"
            "    sampler: Optional[str] = None,\n"
            "    device: Optional[str] = None,\n"
            "    enhance_prompt: bool = False,",
            "def create_ltx_video_pipeline(\n"
            "    ckpt_path: str,\n"
            "    precision: str,\n"
            "    text_encoder_model_name_or_path: str,\n"
            "    sampler: Optional[str] = None,\n"
            "    device: Optional[str] = None,\n"
            "    offload_to_cpu: bool = False,  # LOCAL LOW-VRAM: keep the T5 text encoder on CPU for small GPUs.\n"
            "    enhance_prompt: bool = False,",
        ),
        (
            "text_encoder = T5EncoderModel.from_pretrained(\n"
            "        text_encoder_model_name_or_path, subfolder=\"text_encoder\"\n"
            "    )",
            "text_encoder = T5EncoderModel.from_pretrained(\n"
            "        text_encoder_model_name_or_path,\n"
            "        subfolder=\"text_encoder\",\n"
            "        torch_dtype=torch.float16 if offload_to_cpu else None,\n"
            "        low_cpu_mem_usage=offload_to_cpu,\n"
            "    )",
        ),
        (
            "text_encoder = text_encoder.to(device)",
            "text_encoder = text_encoder.to(\"cpu\" if offload_to_cpu else device)",
        ),
        (
            "    pipeline = create_ltx_video_pipeline(\n"
            "        ckpt_path=ltxv_model_path,\n"
            "        precision=precision,\n"
            "        text_encoder_model_name_or_path=text_encoder_model_name_or_path,\n"
            "        sampler=sampler,\n"
            "        device=device,\n"
            "        enhance_prompt=enhance_prompt,",
            "    pipeline = create_ltx_video_pipeline(\n"
            "        ckpt_path=ltxv_model_path,\n"
            "        precision=precision,\n"
            "        text_encoder_model_name_or_path=text_encoder_model_name_or_path,\n"
            "        sampler=sampler,\n"
            "        device=device,\n"
            "        offload_to_cpu=offload_to_cpu,\n"
            "        enhance_prompt=enhance_prompt,",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "inference.py",
    "# LOCAL LOW-VRAM: create the upsampler on the configured device.",
    [
        (
            "        latent_upsampler = create_latent_upsampler(\n"
            "            spatial_upscaler_model_path, pipeline.device\n"
            "        )",
            "        # LOCAL LOW-VRAM: create the upsampler on the configured device.\n"
            "        latent_upsampler = create_latent_upsampler(\n"
            "            spatial_upscaler_model_path, device\n"
            "        )",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: defer transformer load until conditioning is encoded.",
    [
        (
            "        self.transformer = self.transformer.to(self._execution_device)",
            "        # LOCAL LOW-VRAM: defer transformer load until conditioning is encoded.\n"
            "        if not offload_to_cpu:\n"
            "            self.transformer = self.transformer.to(self._execution_device)",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: move the full VAE only for conditioning encode.",
    [
        (
            "        # 4. Prepare the initial latents using the provided media and conditioning items\n"
            "\n"
            "        # Prepare the initial latents tensor, shape = (b, c, f, h, w)\n"
            "        latents = self.prepare_latents(",
            "        # 4. Prepare the initial latents using the provided media and conditioning items\n"
            "\n"
            "        # LOCAL LOW-VRAM: load only the VAE encoder while encoding conditioning.\n"
            "        if (\n"
            "            offload_to_cpu\n"
            "            and isinstance(self.vae, CausalVideoAutoencoder)\n"
            "            and (media_items is not None or conditioning_items is not None)\n"
            "        ):\n"
            "            self.vae.encoder = self.vae.encoder.to(device)\n"
            "\n"
            "        # Prepare the initial latents tensor, shape = (b, c, f, h, w)\n"
            "        latents = self.prepare_latents(",
        ),
        (
            "        init_latents = latents.clone()  # Used for image_cond_noise_update",
            "        # LOCAL LOW-VRAM: release the encoder before denoising.\n"
            "        if offload_to_cpu and isinstance(self.vae, CausalVideoAutoencoder):\n"
            "            self.vae.encoder = self.vae.encoder.to(\"cpu\")\n"
            "            if device.type == \"cuda\":\n"
            "                torch.cuda.empty_cache()\n"
            "            self.transformer = self.transformer.to(self._execution_device)\n"
            "\n"
            "        init_latents = latents.clone()  # Used for image_cond_noise_update",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: release text encoder after final prompt encoding.",
    [
        (
            "        if offload_to_cpu and self.text_encoder is not None:\n"
            "            self.text_encoder = self.text_encoder.cpu()\n",
            "        if offload_to_cpu and self.text_encoder is not None:\n"
            "            self.text_encoder = self.text_encoder.cpu()\n"
            "            # LOCAL LOW-VRAM: release text encoder after final prompt encoding.\n"
            "            if output_type != \"latent\":\n"
            "                self.text_encoder = None\n",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: free the transformer before VAE decoding.",
    [
        (
            "        latents = self.patchifier.unpatchify(\n"
            "            latents=latents,\n"
            "            output_height=latent_height,\n"
            "            output_width=latent_width,\n"
            "            out_channels=self.transformer.in_channels\n"
            "            // math.prod(self.patchifier.patch_size),\n"
            "        )\n"
            "        if output_type != \"latent\":",
            "        latents = self.patchifier.unpatchify(\n"
            "            latents=latents,\n"
            "            output_height=latent_height,\n"
            "            output_width=latent_width,\n"
            "            out_channels=self.transformer.in_channels\n"
            "            // math.prod(self.patchifier.patch_size),\n"
            "        )\n"
            "        # LOCAL LOW-VRAM: free the transformer before VAE decoding.\n"
            "        if offload_to_cpu and output_type != \"latent\":\n"
            "            self.transformer = None\n"
            "            if device.type == \"cuda\":\n"
            "                torch.cuda.empty_cache()\n"
            "        if output_type != \"latent\":",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: offload one-use upsampler before the final denoise pass.",
    [
        (
            "        upsampled_latents = adain_filter_latent(\n"
            "            latents=upsampled_latents, reference_latents=latents\n"
            "        )\n"
            "\n"
            "        kwargs = original_kwargs",
            "        upsampled_latents = adain_filter_latent(\n"
            "            latents=upsampled_latents, reference_latents=latents\n"
            "        )\n"
            "\n"
            "        # LOCAL LOW-VRAM: offload one-use upsampler before the final denoise pass.\n"
            "        if kwargs.get(\"offload_to_cpu\", False):\n"
            "            self.latent_upsampler = self.latent_upsampler.to(\"cpu\")\n"
            "            del result, latents\n"
            "            if torch.cuda.is_available():\n"
            "                torch.cuda.empty_cache()\n"
            "\n"
            "        kwargs = original_kwargs",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "models" / "autoencoders" / "vae_encode.py",
    "# LOCAL LOW-VRAM: decode long causal videos in overlapping temporal chunks.",
    [
        (
            "def _run_decoder(\n",
            "# LOCAL LOW-VRAM: decode long causal videos in overlapping temporal chunks.\n"
            "def _decode_causal_video_in_chunks(\n"
            "    latents: Tensor,\n"
            "    vae: CausalVideoAutoencoder,\n"
            "    target_shape: Tuple[int, ...],\n"
            "    timestep=None,\n"
            ") -> Tensor:\n"
            "    temporal_scale = vae.temporal_downscale_factor\n"
            "    chunk_size = max(2, int(getattr(vae, \"low_vram_decode_chunk_size\", 8)))\n"
            "    overlap = max(1, int(getattr(vae, \"low_vram_decode_overlap\", 1)))\n"
            "    total_latent_frames = latents.shape[2]\n"
            "    output_frames = 1 + (total_latent_frames - 1) * temporal_scale\n"
            "    output = torch.empty(\n"
            "        (latents.shape[0], 3, output_frames, target_shape[3], target_shape[4]),\n"
            "        dtype=latents.dtype,\n"
            "        device=\"cpu\",\n"
            "    )\n"
            "\n"
            "    chunk_start = 0\n"
            "    while chunk_start < total_latent_frames:\n"
            "        if chunk_start == 0:\n"
            "            overlap_start = 0\n"
            "            chunk_end = min(chunk_size, total_latent_frames)\n"
            "        else:\n"
            "            overlap_start = max(1, chunk_start - overlap - 1)\n"
            "            extra_frames = chunk_start - overlap_start\n"
            "            chunk_end = min(\n"
            "                chunk_start + chunk_size - extra_frames, total_latent_frames\n"
            "            )\n"
            "\n"
            "        latent_tile = latents[:, :, overlap_start:chunk_end]\n"
            "        tile_target_shape = list(target_shape)\n"
            "        tile_target_shape[2] = 1 + (latent_tile.shape[2] - 1) * temporal_scale\n"
            "        decoded_gpu = vae.decode(\n"
            "            latent_tile,\n"
            "            return_dict=False,\n"
            "            target_shape=tuple(tile_target_shape),\n"
            "            timestep=timestep,\n"
            "        )[0]\n"
            "        decoded = decoded_gpu.to(\"cpu\")\n"
            "        del decoded_gpu, latent_tile\n"
            "\n"
            "        if chunk_start == 0:\n"
            "            output[:, :, : decoded.shape[2]] = decoded\n"
            "        else:\n"
            "            decoded = decoded[:, :, 1:]\n"
            "            output_start = 1 + overlap_start * temporal_scale\n"
            "            output_end = min(output_start + decoded.shape[2], output_frames)\n"
            "            decoded = decoded[:, :, : output_end - output_start]\n"
            "            blend_frames = min(overlap * temporal_scale, decoded.shape[2])\n"
            "            if blend_frames > 0:\n"
            "                weights = torch.linspace(\n"
            "                    0, 1, blend_frames + 2, dtype=torch.float32\n"
            "                )[1:-1].to(decoded.dtype).view(1, 1, -1, 1, 1)\n"
            "                output[:, :, output_start : output_start + blend_frames] *= 1 - weights\n"
            "                output[:, :, output_start : output_start + blend_frames] += (\n"
            "                    decoded[:, :, :blend_frames] * weights\n"
            "                )\n"
            "            if output_start + blend_frames < output_end:\n"
            "                output[:, :, output_start + blend_frames : output_end] = (\n"
            "                    decoded[:, :, blend_frames:]\n"
            "                )\n"
            "\n"
            "        del decoded\n"
            "        chunk_start = chunk_end\n"
            "        if latents.device.type == \"cuda\":\n"
            "            torch.cuda.empty_cache()\n"
            "\n"
            "    return output\n"
            "\n"
            "\ndef _run_decoder(\n",
        ),
        (
            "        image = vae.decode(\n"
            "            un_normalize_latents(latents, vae, vae_per_channel_normalize),\n"
            "            return_dict=False,\n"
            "            target_shape=(\n"
            "                1,\n"
            "                3,\n"
            "                fl * temporal_scale if is_video else 1,\n"
            "                hl * spatial_scale,\n"
            "                wl * spatial_scale,\n"
            "            ),\n"
            "            **vae_decode_kwargs,\n"
            "        )[0]",
            "        normalized_latents = un_normalize_latents(\n"
            "            latents, vae, vae_per_channel_normalize\n"
            "        )\n"
            "        target_shape = (\n"
            "            1,\n"
            "            3,\n"
            "            fl * temporal_scale if is_video else 1,\n"
            "            hl * spatial_scale,\n"
            "            wl * spatial_scale,\n"
            "        )\n"
            "        if (\n"
            "            is_video\n"
            "            and isinstance(vae, CausalVideoAutoencoder)\n"
            "            and getattr(vae, \"low_vram_decode\", False)\n"
            "            and latents.shape[2] > getattr(vae, \"low_vram_decode_chunk_size\", 8)\n"
            "        ):\n"
            "            image = _decode_causal_video_in_chunks(\n"
            "                normalized_latents, vae, target_shape, **vae_decode_kwargs\n"
            "            )\n"
            "        else:\n"
            "            image = vae.decode(\n"
            "                normalized_latents,\n"
            "                return_dict=False,\n"
            "                target_shape=target_shape,\n"
            "                **vae_decode_kwargs,\n"
            "            )[0]",
        ),
    ],
)

# Be defensive at the actual failing Linear: a multi-scale/offload transition
# must never leave the transformer on CPU while its latent input is on CUDA.
patch_file(
    REPO / "ltx_video" / "models" / "transformers" / "transformer3d.py",
    "# LOCAL LOW-VRAM: align transformer placement with latent inputs.",
    [
        (
            "        # 1. Input\n"
            "        hidden_states = self.patchify_proj(hidden_states)",
            "        # 1. Input\n"
            "        # LOCAL LOW-VRAM: align transformer placement with latent inputs.\n"
            "        if self.patchify_proj.weight.device != hidden_states.device:\n"
            "            self.to(hidden_states.device)\n"
            "        hidden_states = self.patchify_proj(hidden_states)",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: keep encoder masks on the encoder device until encoding ends.",
    [
        (
            "            prompt_attention_mask = text_inputs.attention_mask\n"
            "            prompt_attention_mask = prompt_attention_mask.to(text_enc_device)\n"
            "            prompt_attention_mask = prompt_attention_mask.to(device)\n\n"
            "            prompt_embeds = self.text_encoder(\n"
            "                text_input_ids.to(text_enc_device), attention_mask=prompt_attention_mask\n"
            "            )\n"
            "            prompt_embeds = prompt_embeds[0]",
            "            # LOCAL LOW-VRAM: keep encoder masks on the encoder device until encoding ends.\n"
            "            prompt_attention_mask = text_inputs.attention_mask.to(text_enc_device)\n"
            "            prompt_embeds = self.text_encoder(\n"
            "                text_input_ids.to(text_enc_device), attention_mask=prompt_attention_mask\n"
            "            )\n"
            "            prompt_embeds = prompt_embeds[0]\n"
            "            prompt_attention_mask = prompt_attention_mask.to(device)",
        ),
        (
            "            negative_prompt_attention_mask = uncond_input.attention_mask\n"
            "            negative_prompt_attention_mask = negative_prompt_attention_mask.to(\n"
            "                text_enc_device\n"
            "            )\n\n"
            "            negative_prompt_embeds = self.text_encoder(\n"
            "                uncond_input.input_ids.to(text_enc_device),\n"
            "                attention_mask=negative_prompt_attention_mask,\n"
            "            )\n"
            "            negative_prompt_embeds = negative_prompt_embeds[0]",
            "            negative_prompt_attention_mask = uncond_input.attention_mask.to(\n"
            "                text_enc_device\n"
            "            )\n"
            "            negative_prompt_embeds = self.text_encoder(\n"
            "                uncond_input.input_ids.to(text_enc_device),\n"
            "                attention_mask=negative_prompt_attention_mask,\n"
            "            )\n"
            "            negative_prompt_embeds = negative_prompt_embeds[0]\n"
            "            negative_prompt_attention_mask = negative_prompt_attention_mask.to(device)",
        ),
    ],
)

# LTX's multi-scale pipeline calls the same pipeline twice.  The first call
# offloads the transformer to CPU; Diffusers would then infer CPU as the
# execution device for the second call even though the latents are on CUDA.
patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: preserve the configured execution device across offload.",
    [
        (
            "class LTXVideoPipeline(DiffusionPipeline):\n",
            "class LTXVideoPipeline(DiffusionPipeline):\n"
            "    @property\n"
            "    def _execution_device(self):\n"
            "        # LOCAL LOW-VRAM: preserve the configured execution device across offload.\n"
            "        configured_device = getattr(self, \"_ltx_execution_device\", None)\n"
            "        if configured_device is not None:\n"
            "            return torch.device(configured_device)\n"
            "        return super()._execution_device\n\n",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "inference.py",
    "# LOCAL LOW-VRAM: remember the execution device for multi-scale passes.",
    [
        (
            "    pipeline = LTXVideoPipeline(**submodel_dict)\n"
            "    pipeline = pipeline.to(device)\n"
            "    return pipeline",
            "    pipeline = LTXVideoPipeline(**submodel_dict)\n"
            "    pipeline = pipeline.to(device)\n"
            "    # LOCAL LOW-VRAM: remember the execution device for multi-scale passes.\n"
            "    pipeline._ltx_execution_device = torch.device(device)\n"
            "    return pipeline",
        ),
    ],
)

# Keep the large transformer and T5 encoder on CPU until each is needed, and
# enable temporal VAE decode chunking for 8 GB GPUs.
patch_file(
    REPO / "ltx_video" / "inference.py",
    "# LOCAL LOW-VRAM: stage large models and stream VAE decode.",
    [
        (
            "    pipeline = LTXVideoPipeline(**submodel_dict)\n"
            "    pipeline = pipeline.to(device)\n"
            "    # LOCAL LOW-VRAM: remember the execution device for multi-scale passes.\n"
            "    pipeline._ltx_execution_device = torch.device(device)\n"
            "    return pipeline",
            "    pipeline = LTXVideoPipeline(**submodel_dict)\n"
            "    if offload_to_cpu:\n"
            "        pipeline.vae = pipeline.vae.to(device)\n"
            "        pipeline.transformer = pipeline.transformer.to(\"cpu\")\n"
            "        pipeline.text_encoder = pipeline.text_encoder.to(\"cpu\")\n"
            "    else:\n"
            "        pipeline = pipeline.to(device)\n"
            "    # LOCAL LOW-VRAM: remember the execution device for multi-scale passes.\n"
            "    pipeline._ltx_execution_device = torch.device(device)\n"
            "    # LOCAL LOW-VRAM: stage large models and stream VAE decode.\n"
            "    if offload_to_cpu:\n"
            "        pipeline.text_encoder = pipeline.text_encoder.to(\"cpu\")\n"
            "        pipeline.transformer = pipeline.transformer.to(\"cpu\")\n"
            "        pipeline.vae.low_vram_decode = True\n"
            "        pipeline.vae.low_vram_decode_chunk_size = 8\n"
            "        pipeline.vae.low_vram_decode_overlap = 1\n"
            "        if torch.cuda.is_available():\n"
            "            torch.cuda.empty_cache()\n"
            "    return pipeline",
        ),
    ],
)

# Keep model weights on host RAM until their stage starts. This prevents the
# VAE and FP8 transformer from occupying VRAM together during pipeline setup.
patch_file(
    REPO / "ltx_video" / "inference.py",
    "# LOCAL LOW-VRAM: stage VAE and transformer on CPU during initialization.",
    [
        (
            "    transformer = transformer.to(device)\n"
            "    vae = vae.to(device)\n"
            "    text_encoder = text_encoder.to(\"cpu\" if offload_to_cpu else device)",
            "    # LOCAL LOW-VRAM: stage VAE and transformer on CPU during initialization.\n"
            "    transformer = transformer.to(\"cpu\" if offload_to_cpu else device)\n"
            "    vae = vae.to(\"cpu\" if offload_to_cpu else device)\n"
            "    text_encoder = text_encoder.to(\"cpu\" if offload_to_cpu else device)",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "inference.py",
    "# LOCAL LOW-VRAM: keep VAE off GPU while transformer is staged.",
    [
        (
            "    if offload_to_cpu:\n"
            "        pipeline.vae = pipeline.vae.to(device)\n"
            "        pipeline.transformer = pipeline.transformer.to(\"cpu\")",
            "    if offload_to_cpu:\n"
            "        # LOCAL LOW-VRAM: keep VAE off GPU while transformer is staged.\n"
            "        pipeline.vae = pipeline.vae.to(\"cpu\")\n"
            "        pipeline.transformer = pipeline.transformer.to(\"cpu\")",
        ),
    ],
)

# Stage the full VAE only for conditioning encode, then stage just its decoder
# for final output. This leaves VRAM for transformer inference and decode.
patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: stage only the VAE decoder for chunked decode.",
    [
        (
            "            self.vae.encoder = self.vae.encoder.to(device)\n"
            "\n"
            "        # Prepare the initial latents tensor, shape = (b, c, f, h, w)",
            "            self.vae = self.vae.to(device)\n"
            "\n"
            "        # Prepare the initial latents tensor, shape = (b, c, f, h, w)",
        ),
        (
            "        if offload_to_cpu and isinstance(self.vae, CausalVideoAutoencoder):\n"
            "            self.vae.encoder = self.vae.encoder.to(\"cpu\")\n"
            "            if device.type == \"cuda\":",
            "        if offload_to_cpu and isinstance(self.vae, CausalVideoAutoencoder):\n"
            "            self.vae = self.vae.to(\"cpu\")\n"
            "            if device.type == \"cuda\":",
        ),
        (
            "        if offload_to_cpu and output_type != \"latent\":\n"
            "            self.transformer = None\n"
            "            if device.type == \"cuda\":\n"
            "                torch.cuda.empty_cache()",
            "        if offload_to_cpu and output_type != \"latent\":\n"
            "            self.transformer = None\n"
            "            # LOCAL LOW-VRAM: stage only the VAE decoder for chunked decode.\n"
            "            self.vae.decoder = self.vae.decoder.to(device)\n"
            "            self.vae.post_quant_conv = self.vae.post_quant_conv.to(device)\n"
            "            self.vae.latent_norm_out = self.vae.latent_norm_out.to(device)\n"
            "            if device.type == \"cuda\":\n"
            "                torch.cuda.empty_cache()",
        ),
        (
            "            if self._execution_device == \"cuda\":\n"
            "                torch.cuda.empty_cache()",
            "            if self._execution_device.type == \"cuda\":\n"
            "                torch.cuda.empty_cache()",
        ),
    ],
)

# Latent statistics are CPU buffers when only the VAE decoder is staged.
patch_file(
    REPO / "ltx_video" / "models" / "autoencoders" / "vae_encode.py",
    "# LOCAL LOW-VRAM: move latent statistics to the tensor device.",
    [
        (
            "def normalize_latents(\n"
            "    latents: Tensor, vae: AutoencoderKL, vae_per_channel_normalize: bool = False\n"
            ") -> Tensor:\n"
            "    return (\n"
            "        (latents - vae.mean_of_means.to(latents.dtype).view(1, -1, 1, 1, 1))\n"
            "        / vae.std_of_means.to(latents.dtype).view(1, -1, 1, 1, 1)\n"
            "        if vae_per_channel_normalize\n"
            "        else latents * vae.config.scaling_factor\n"
            "    )",
            "# LOCAL LOW-VRAM: move latent statistics to the tensor device.\n"
            "def normalize_latents(\n"
            "    latents: Tensor, vae: AutoencoderKL, vae_per_channel_normalize: bool = False\n"
            ") -> Tensor:\n"
            "    return (\n"
            "        (latents - vae.mean_of_means.to(device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1))\n"
            "        / vae.std_of_means.to(device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)\n"
            "        if vae_per_channel_normalize\n"
            "        else latents * vae.config.scaling_factor\n"
            "    )",
        ),
        (
            "def un_normalize_latents(\n"
            "    latents: Tensor, vae: AutoencoderKL, vae_per_channel_normalize: bool = False\n"
            ") -> Tensor:\n"
            "    return (\n"
            "        latents * vae.std_of_means.to(latents.dtype).view(1, -1, 1, 1, 1)\n"
            "        + vae.mean_of_means.to(latents.dtype).view(1, -1, 1, 1, 1)\n"
            "        if vae_per_channel_normalize\n"
            "        else latents / vae.config.scaling_factor\n"
            "    )",
            "def un_normalize_latents(\n"
            "    latents: Tensor, vae: AutoencoderKL, vae_per_channel_normalize: bool = False\n"
            ") -> Tensor:\n"
            "    return (\n"
            "        latents * vae.std_of_means.to(device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)\n"
            "        + vae.mean_of_means.to(device=latents.device, dtype=latents.dtype).view(1, -1, 1, 1, 1)\n"
            "        if vae_per_channel_normalize\n"
            "        else latents / vae.config.scaling_factor\n"
            "    )",
        ),
    ],
)

patch_file(
    REPO / "ltx_video" / "pipelines" / "pipeline_ltx_video.py",
    "# LOCAL LOW-VRAM: move the full VAE only for conditioning encode.",
    [
        (
            "        # LOCAL LOW-VRAM: load only the VAE encoder while encoding conditioning.",
            "        # LOCAL LOW-VRAM: move the full VAE only for conditioning encode.",
        ),
    ],
)
