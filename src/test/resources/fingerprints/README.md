# Synthetic Fingerprint Test Dataset

## Overview

This directory contains artificially generated fingerprint images used exclusively for testing the fingerprint processing pipeline.

No real fingerprint scans or personally identifiable biometric data are included.

## Data Source

Images were generated using the [Synthetic Fingerprint Generator](https://github.com/smokeofc/synthetic-fingerprint-generator).

The dataset contains five synthetic fingerprint pattern classes:

- Identity 0: Right Loop
- Identity 1: Left Loop
- Identity 2: Whorl
- Identity 3: Double Loop
- Identity 4: Tented Arch

Multiple impressions are generated for each identity using different seeds and generator settings.

## Filename Convention

File format: `fingerprint_<pattern>_<seed>_<resolution>.tiff`

Example: `fingerprint_loop_left_1337_512.tiff`

## Usage

The images are used by the automated Maven test pipeline to verify:

Image degradation algorithms.
SourceAFIS template extraction.
Fingerprint matching.
PostgreSQL storage and retrieval.

Generated degraded images and temporary test artifacts are stored under Maven's target/ directory and are not committed to the repository.

## Limitations

These images are intended for software integration testing, not realistic biometric performance evaluation or EER benchmarking.

Different generated seeds do not necessarily represent realistic impressions of the same physical finger.

## Attribution

Synthetic images were generated using the [Synthetic Fingerprint Generator](https://github.com/smokeofc/synthetic-fingerprint-generator).
