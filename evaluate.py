import argparse
import os
import json
from app.services.report_generator import generate_report

def main():
    parser = argparse.ArgumentParser(description="Evaluate the meeting report generator")
    parser.add_argument("--audio", required=True, help="Path to the audio file")
    parser.add_argument("--reference_transcript", help="Path to reference transcript text file")
    parser.add_argument("--reference_summary", help="Path to reference summary text file")
    args = parser.parse_args()

    if not os.path.exists(args.audio):
        print(f"Error: File {args.audio} not found.")
        return

    ref_transcript = None
    if args.reference_transcript and os.path.exists(args.reference_transcript):
        with open(args.reference_transcript, 'r') as f:
            ref_transcript = f.read()
            
    ref_summary = None
    if args.reference_summary and os.path.exists(args.reference_summary):
        with open(args.reference_summary, 'r') as f:
            ref_summary = f.read()

    print(f"Running evaluation on {args.audio}...")
    pdf_path = generate_report(
        audio_path=args.audio,
        reference_transcript=ref_transcript,
        reference_summary=ref_summary
    )
    
    print(f"Evaluation complete! PDF saved to: {pdf_path}")
    print("Run `mlflow ui` to view the detailed metrics (WER, ROUGE, and Latency) logged.")

if __name__ == "__main__":
    main()
