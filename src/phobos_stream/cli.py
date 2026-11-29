"""Command Line Interface (CLI) for PhobosStream."""

from pathlib import Path
from typing import Optional
import click
import uvicorn

from phobos_stream.media import save_rgb_mp4, save_rgb_png
from phobos_stream.pipeline.stream_engine import PhobosStreamEngine
from phobos_stream.pipelines.hf_diffusers import HFDiffusersStreamEngine
from phobos_stream.server.app import create_app
from phobos_stream.storage.layout import ModelShardsManifest
from phobos_stream.storage.sharder import DiffusionSharder
from phobos_stream.streaming import BlockStreamMode
from phobos_stream.types import BackendType, GenerationConfig


@click.group()
def main() -> None:
    """PhobosStream: Universal Zero-VRAM Video & Image Diffusion Streaming Engine."""
    pass


@main.command()
@click.option("--host", default="127.0.0.1", help="Host interface to bind (the API has no authentication; 0.0.0.0 exposes it to your network)")
@click.option("--port", default=8088, type=int, help="Port to listen on")
@click.option("--hf-model", default=None, help="HuggingFace repo ID or local Diffusers path (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers)")
@click.option("--manifest-path", default=None, type=click.Path(exists=True), help="Path to manifest.json")
@click.option("--stream-mode", default="hybrid_budget", type=click.Choice(["hybrid_budget", "cpu_offload", "mmap_stream", "stage_only"]))
@click.option("--vram-budget-mb", default=None, type=float, help="Optional GPU VRAM budget in MB for hybrid block residency")
@click.option("--ram-budget-mb", default=None, type=float, help="Optional CPU RAM budget in MB for hybrid block residency")
@click.option("--cache-thresh", default=0.0, type=float, help="Optional TeaCache / First-Block Residual Cache relative L1 threshold (e.g. 0.12)")
@click.option("--backend", default="auto", type=click.Choice(["auto", "mlx", "cuda", "gguf", "cpu"]))
@click.option("--allow-synthetic", is_flag=True, default=False, help="Allow synthetic benchmark weights when no model is set")
@click.option("--cors-origin", "cors_origins", multiple=True, help="Browser origin allowed to call the API (repeatable; none by default)")
@click.option("--allow-url-and-path-inputs", is_flag=True, default=False, help="Let clients pass URLs and server file paths as input_image (trusted networks only)")
def serve(
    host: str,
    port: int,
    hf_model: Optional[str],
    manifest_path: Optional[str],
    stream_mode: str,
    vram_budget_mb: Optional[float],
    ram_budget_mb: Optional[float],
    cache_thresh: float,
    backend: str,
    allow_synthetic: bool,
    cors_origins: tuple,
    allow_url_and_path_inputs: bool,
) -> None:
    """Launch the OpenAI/Sora-compatible HTTP & WebSocket API Gateway."""
    manifest = ModelShardsManifest.load(Path(manifest_path)) if manifest_path else None
    app = create_app(
        manifest=manifest,
        backend_type=BackendType(backend),
        allow_synthetic=allow_synthetic,
        hf_model_id=hf_model,
        stream_mode=BlockStreamMode(stream_mode),
        vram_budget_mb=vram_budget_mb,
        ram_budget_mb=ram_budget_mb,
        cache_rel_l1_thresh=cache_thresh,
        cors_origins=cors_origins,
        allow_url_and_path_inputs=allow_url_and_path_inputs,
    )
    target = hf_model or (manifest.model_name if manifest else "default")
    click.echo(f"[*] Starting PhobosStream Gateway on http://{host}:{port} [Model: {target} | Mode: {stream_mode}]")
    uvicorn.run(app, host=host, port=port)


@main.command()
@click.option("--prompt", required=True, help="Text description of the desired video or image")
@click.option("--negative-prompt", default="", help="Negative prompt for guidance")
@click.option("--video/--image", default=True, help="Generate video (default) or image")
@click.option("--height", default=480, type=int, help="Output height in pixels")
@click.option("--width", default=720, type=int, help="Output width in pixels")
@click.option("--frames", default=17, type=int, help="Number of video frames when --video is set")
@click.option("--fps", default=24, type=int, help="Video frame rate when --video is set")
@click.option("--steps", default=20, type=int, help="Denoising steps")
@click.option("--guidance-scale", default=6.0, type=float, help="Classifier-free guidance scale")
@click.option("--hf-model", default=None, help="HuggingFace repo ID or local Diffusers path (e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers)")
@click.option("--stream-mode", default="hybrid_budget", type=click.Choice(["hybrid_budget", "cpu_offload", "mmap_stream", "stage_only"]))
@click.option("--vram-budget-mb", default=None, type=float, help="Optional GPU VRAM budget in MB")
@click.option("--ram-budget-mb", default=None, type=float, help="Optional CPU RAM budget in MB")
@click.option("--cache-thresh", default=0.0, type=float, help="Optional TeaCache / First-Block Residual Cache relative L1 threshold (e.g. 0.12)")
@click.option("--input-image", default=None, help="Optional conditioning image path or URL for Image-to-Video (I2V)")
@click.option("--manifest-path", default=None, type=click.Path(exists=True), help="Path to shard manifest.json")
@click.option("--allow-synthetic", is_flag=True, default=False, help="Explicitly run synthetic benchmark mode")
@click.option("--output", "-o", default="outputs/generated.mp4", help="Output file path (.mp4 or .png)")
@click.option("--backend", default="auto", type=click.Choice(["auto", "mlx", "cuda", "gguf", "cpu"]))
def generate(
    prompt: str,
    negative_prompt: str,
    video: bool,
    height: int,
    width: int,
    frames: int,
    fps: int,
    steps: int,
    guidance_scale: float,
    hf_model: Optional[str],
    stream_mode: str,
    vram_budget_mb: Optional[float],
    ram_budget_mb: Optional[float],
    cache_thresh: float,
    input_image: Optional[str],
    manifest_path: Optional[str],
    allow_synthetic: bool,
    output: str,
    backend: str,
) -> None:
    """Generate a video or image via zero-VRAM streaming and save to disk."""
    config = GenerationConfig(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=frames if video else 1,
        fps=fps,
        steps=steps,
        guidance_scale=guidance_scale,
        cache_rel_l1_thresh=cache_thresh,
        input_image=input_image,
    )

    if hf_model:
        runner = HFDiffusersStreamEngine(
            model_id_or_path=hf_model,
            device="cpu" if backend == "cpu" else "auto",
            stream_mode=BlockStreamMode(stream_mode),
            vram_budget_mb=vram_budget_mb,
            ram_budget_mb=ram_budget_mb,
            cache_rel_l1_thresh=cache_thresh,
        )
        click.echo(f"[*] Generating {'Video' if video else 'Image'} via Real HF Pipeline [{hf_model}] ({stream_mode})...")
        rgb_frames, metrics = runner.generate(
            config,
            progress_callback=lambda step, total, stage: click.echo(f"[{stage}] Step {step}/{total}"),
        )
    else:
        if manifest_path:
            manifest = ModelShardsManifest.load(Path(manifest_path))
            if allow_synthetic:
                manifest.allow_synthetic = True
        elif allow_synthetic:
            manifest = ModelShardsManifest(
                model_name="wan2.1-synthetic-benchmark",
                architecture="wan2.1",
                num_blocks=4,
                hidden_size=2048,
                allow_synthetic=True,
            )
        else:
            raise click.UsageError(
                "Provide `--hf-model <repo_id>` (e.g. `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`) or `--manifest-path`, "
                "or pass `--allow-synthetic` for synthetic benchmarking."
            )
        engine = PhobosStreamEngine(manifest=manifest, backend_type=BackendType(backend))
        click.echo(f"[*] Generating {'Video' if video else 'Image'} with PhobosStream...")
        rgb_frames, metrics = engine.generate(
            config,
            progress_callback=lambda step, total, stage: click.echo(f"[{stage}] Step {step}/{total}"),
        )

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if video and rgb_frames.shape[0] > 1:
        mp4_path = save_rgb_mp4(rgb_frames, out_path.with_suffix(".mp4"), fps=fps)
        preview_path = save_rgb_png(rgb_frames[0], out_path.with_suffix(".png"))
        click.echo(f"[+] Saved MP4 video {rgb_frames.shape} to {mp4_path} and preview to {preview_path}")
    else:
        png_path = save_rgb_png(rgb_frames[0], out_path.with_suffix(".png"))
        click.echo(f"[+] Saved PNG image {rgb_frames[0].shape} to {png_path}")

    click.echo(f"[+] Generation Completed in {metrics.total_time_sec:.2f}s!")
    click.echo(f"[+] Peak Memory: {metrics.peak_vram_mb:.1f} MB | I/O Speed: {metrics.io_throughput_mb_s:.1f} MB/s")


@main.command()
@click.option("--model-dir", required=True, type=click.Path(exists=True), help="Directory or .safetensors file")
@click.option("--output-dir", default=None, type=click.Path(), help="Output directory for shards and manifest.json")
@click.option("--architecture", default="wan2.1", help="Model architecture (wan2.1, flux, hunyuan, cogvideox)")
@click.option("--hidden-size", default=4096, type=int, help="Transformer hidden dimension")
@click.option("--partition/--virtual", default=False, help="Physically split block files or write virtual manifest")
def shard(
    model_dir: str,
    output_dir: Optional[str],
    architecture: str,
    hidden_size: int,
    partition: bool,
) -> None:
    """Index or physically shard safetensors weights for zero-copy block streaming."""
    model_path = Path(model_dir)
    out_path = (
        Path(output_dir)
        if output_dir
        else (model_path.parent / "shards" if model_path.is_file() else model_path / "shards")
    )
    sharder = DiffusionSharder(model_dir=model_path, output_dir=out_path)
    manifest = sharder.build_virtual_manifest(architecture=architecture, hidden_size=hidden_size)
    if partition:
        manifest_file = sharder.partition_to_disk(manifest)
    else:
        out_path.mkdir(parents=True, exist_ok=True)
        manifest_file = out_path / "manifest.json"
        manifest.save(manifest_file)
    click.echo(f"[+] Indexed {manifest.num_blocks} blocks -> {manifest_file}")


@main.command()
@click.option("--steps", default=10, type=int, help="Benchmark denoising steps")
@click.option("--blocks", default=8, type=int, help="Simulated transformer blocks")
@click.option("--backend", default="auto", type=click.Choice(["auto", "mlx", "cuda", "gguf", "cpu"]))
def benchmark(steps: int, blocks: int, backend: str) -> None:
    """Run an end-to-end synthetic streaming benchmark."""
    manifest = ModelShardsManifest(
        model_name="synthetic-dit",
        architecture="wan2.1",
        num_blocks=blocks,
        hidden_size=2048,
        allow_synthetic=True,
    )
    engine = PhobosStreamEngine(manifest=manifest, backend_type=BackendType(backend))
    config = GenerationConfig(
        prompt="A robotic cheetah sprinting through futuristic neon Tokyo at sunset",
        num_frames=25,
        steps=steps,
    )
    click.echo(f"[*] Running PhobosStream Synthetic Benchmark on backend [{engine.backend.name}]...")
    rgb_frames, metrics = engine.generate(config)
    click.echo("=" * 60)
    click.echo(f"Output Shape:      {rgb_frames.shape} (uint8 RGB)")
    click.echo(f"Total Latency:     {metrics.total_time_sec:.3f} s")
    click.echo(f"Denoising Latency: {metrics.denoising_time_sec:.3f} s ({metrics.denoising_time_sec / steps:.3f} s/step)")
    click.echo(f"Peak VRAM/RAM:     {metrics.peak_vram_mb:.2f} MB")
    click.echo(f"I/O Throughput:    {metrics.io_throughput_mb_s:.1f} MB/s")
    click.echo("=" * 60)


if __name__ == "__main__":
    main()
