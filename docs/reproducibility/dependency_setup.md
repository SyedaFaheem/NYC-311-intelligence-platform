# Dependency Setup Guide

## Project

NYC 311 Intelligence Platform

## Observed Python Version

3.11.1

This is the observed version used by the existing
project environment, not a verified minimum or
maximum supported Python version.

## Existing Requirements

The original dependency declaration is:

`requirements.txt`

It remains unchanged.

## New Environment Setup

The following commands are intended for a separate,
authorized reproduction environment.

Do not execute them against the preserved reference
environment as part of Task 10.5.

Create an isolated Python environment:

    python -m venv .venv

Activate the environment using the appropriate
activation procedure for the target platform.

After reviewing requirements and package sources,
install the declared dependencies:

    python -m pip install -r requirements.txt

Check installed dependency consistency:

    python -m pip check

## Observed Dependency Snapshot

A candidate snapshot has been generated locally:

`reports/day10_completion/reproducibility/requirements_observed_candidate.txt`

It records observed versions for supported active
declared requirements.

It is not a complete transitive dependency lockfile
and does not establish cross-platform compatibility.

## Compatibility Review

- Active declared requirements compatible:
  True

- Installed dependency consistency passed:
  True

- Nonstandard requirements requiring review:
  0

- Core project dependencies available:
  12

## Known Compatibility Warnings

Previous automated testing reported 143 warnings,
including:

- Pandas4Warning
- StarletteDeprecationWarning

These warnings were documented rather than
suppressed or resolved through unapproved upgrades.

## Reproducibility Limitations

A fresh environment installation has not been
performed during this task.

Exact future reproducibility may depend on package
availability, transitive dependency versions,
data snapshot availability and model compatibility.

## Publication

Dependency inventories and candidate version
snapshots require publication review.

The original repository security restrictions remain
in effect.
