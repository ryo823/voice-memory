"""Diarization worker. Runs in the dedicated .venv-diarize (sherpa-onnx + soundfile only), as a plain script:
it must not import voice_memory. Reads a mono 16 kHz wav, prints {"turns": [[start, end, speaker], ...]} on
stdout (seconds relative to the wav). Any error -> non-zero exit, message on stderr."""
import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--segmentation-model", required=True)
    ap.add_argument("--embedding-model", required=True)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--num-threads", type=int, default=2)
    a = ap.parse_args()

    import sherpa_onnx
    import soundfile as sf

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=a.segmentation_model),
            num_threads=a.num_threads),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=a.embedding_model, num_threads=a.num_threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=a.threshold),
        min_duration_on=0.3, min_duration_off=0.5)
    if not config.validate():
        print("invalid diarization config (model path?)", file=sys.stderr)
        return 2
    sd = sherpa_onnx.OfflineSpeakerDiarization(config)
    samples, rate = sf.read(a.audio, dtype="float32", always_2d=True)
    samples = samples[:, 0]
    if rate != sd.sample_rate:
        print(f"expected {sd.sample_rate} Hz audio, got {rate}", file=sys.stderr)
        return 2
    result = sd.process(samples).sort_by_start_time()
    json.dump({"turns": [[r.start, r.end, r.speaker] for r in result]}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
