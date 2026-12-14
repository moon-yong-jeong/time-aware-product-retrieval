#!/usr/bin/env bash
# Shell entry point for the sample pipeline.
cd "$(dirname "$0")" && exec python run_sample.py "$@"
