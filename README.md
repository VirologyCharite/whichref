[![PyPI](https://img.shields.io/pypi/v/whichref.svg)](https://pypi.org/project/whichref/)
[![Python Version](https://img.shields.io/pypi/pyversions/whichref.svg)](https://pypi.org/project/whichref/)
[![Downloads](https://img.shields.io/pypi/dm/whichref.svg)](https://pypi.org/project/whichref/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://github.com/VirologyCharite/whichref/actions/workflows/publish.yml/badge.svg)](https://github.com/VirologyCharite/whichref/actions/workflows/publish.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Last Commit](https://img.shields.io/github/last-commit/VirologyCharite/whichref)](https://github.com/VirologyCharite/whichref/commits/main)
[![Open Issues](https://img.shields.io/github/issues/VirologyCharite/whichref)](https://github.com/VirologyCharite/whichref/issues)

# whichref

NOTE: This project is under active development and is not really ready
for use. Any/everything may change! All the below works, but there is
much still to do.

`whichref` helps you figure out which of several candidate reference
sequences your sequencing reads actually belong to.

Give it one FASTA file holding multiple candidate references (for example,
several genotypes or strains of a virus) and one or more FASTQ files of
reads. It aligns the reads against all the candidates at once, using one
or more aligners (currently `bowtie2` and `bwa mem`), and then clusters
the candidate references by how similar their sets of matching reads are
to each other. References that explain essentially the same reads get
grouped into one cluster, so you can see at a glance which reference (or
small family of near-identical references) your data actually supports,
rather than guessing from a single best-hit alignment.

For each cluster it reports, per reference:

- read count, and coverage breadth/min/max/mean/median/standard deviation
- an interactive per-read coverage plot and a small static thumbnail
- how many reads were "subtracted" because they were already explained by
  an earlier, larger cluster (so the same evidence isn't double-counted)

For each cluster with more than one member it also draws a Jaccard
similarity heatmap between its references, so you can see how closely
related the references in that cluster are to each other.

All of this is written out as a self-contained HTML report (plus Parquet
files, for further analysis in Python/polars, R, etc.).

## Requirements

- Python 3.11 or later.
- The aligners you intend to use, and `samtools`, on your `PATH`:
  - [`bowtie2`](https://bowtie-bio.sourceforge.net/bowtie2/) (and
    `bowtie2-build`)
  - [`bwa`](https://github.com/lh3/bwa) (for `bwa mem`)
  - [`samtools`](https://www.htslib.org/) -- used internally to sort,
    filter and merge alignments, regardless of which aligner(s) you use.

`whichref` itself does not install these tools; it just calls them as
subprocesses. On macOS with Homebrew, for example:

```sh
brew install bowtie2 bwa samtools
```

## Installation

`whichref` is a command-line tool, published on PyPI as `whichref`.

With [uv](https://docs.astral.sh/uv/):

```sh
# Install it as a standalone command, available everywhere:
uv tool install whichref

# Or run it once without installing it:
uvx whichref --help

# Or add it to a project you're working in:
uv add whichref
```

Without uv, plain `pip` works too:

```sh
pip install whichref
```

Any of these give you a `whichref` command on your `PATH`.

## How it works: the four steps

A `whichref` run has four steps, each a subcommand, all sharing one
`--working-dir` that accumulates their output:

1. `whichref index` -- build an index of your reference FASTA, once, for
   each aligner you want to use.
2. `whichref align` -- align one or more FASTQ files against that index.
   You can run this more than once (e.g. once per sequencing lane, or to
   add more reads later); each run adds its own per-file results without
   touching what's already there.
3. `whichref merge-align` -- merge all of the per-file alignments from
   step 2 into one combined BAM and Parquet file per aligner.
4. `whichref cluster` -- cluster the merged results and write the HTML
   report.

### 1. Build the index

```sh
whichref index --reference candidates.fasta --working-dir out
```

By default this builds an index for both `bowtie2` and `bwa-mem`; pass
`--aligners bowtie2` (or `bwa-mem`, or a comma-separated list) to build
only some of them. Use `--threads` to control parallelism, and
`--bowtie2-build-args`/`--bwa-index-args` to pass extra arguments
straight through to `bowtie2-build`/`bwa index`.

`whichref index` refuses to rebuild an index once `align`, `merge-align`
or `cluster` have written anything under `out`, since that would silently
invalidate it; pass `--force` if you really mean to rebuild anyway.

### 2. Align your reads

```sh
# Paired-end:
whichref align --working-dir out \
  --reads1 sample_R1.fastq.gz --reads2 sample_R2.fastq.gz

# Single-end:
whichref align --working-dir out --reads sample.fastq.gz
```

`--reads1`/`--reads2` (paired-end) and `--reads` (single-end) each accept
a comma-separated list and/or can be repeated, and can be combined in one
call -- so you can align several lanes' worth of files, paired and
single-end together, in a single `whichref align` invocation, or across
several invocations as new files arrive. Each file (or pair) is aligned
separately; running `align` again on a file it's already processed is
rejected unless you pass `--force`.

Pass `--read-group` to tag every file in that invocation with a read
group, as comma-separated `TAG:VALUE` pairs (an `ID` is required), e.g.:

```sh
whichref align --working-dir out --reads1 lane1_R1.fastq.gz \
  --reads2 lane1_R2.fastq.gz \
  --read-group "ID:lane1,SM:sample1,LB:lib1,PL:ILLUMINA"
```

Other useful flags: `--aligners` (as for `index`), `--threads`,
`--bwa-mem-threshold` (score-ratio, in `(0.1, 1.0]`, above which a
reference tie is kept for `bwa mem`), `--bowtie2-match-args`/
`--bwa-mem-match-args` to override the default alignment arguments, and
`-n`/`--dry-run` to print the commands that would run without running
them.

### 3. Merge the per-file alignments

```sh
whichref merge-align --working-dir out
```

This merges every file aligned so far (for each aligner that has any) into
one BAM and Parquet file per aligner. Run it again with `--force` if you
`align` more files later and want to fold them in.

### 4. Cluster and report

```sh
whichref cluster --working-dir out
```

This writes `out/clusters/index.html`, plus one Parquet file per aligner.
Useful flags:

- `--jaccard-merge-if-gte-threshold` (default `0.8`) -- how similar two
  references' read sets must be (by Jaccard similarity) to merge into one
  cluster.
- `--no-cluster-subtract` -- by default, once a cluster is formed its
  reads are subtracted from references not yet clustered, so reads
  already explained by an earlier, larger cluster don't also inflate a
  smaller, overlapping one; pass this to cluster on the raw read sets
  instead.
- `--reference-metadata` -- a TSV file (first column: reference id,
  matching the FASTA header up to the first space) whose other columns get
  added to the report's tables, e.g. a genotype or species label per
  reference.
- `--title` -- a custom title for the HTML report, in place of the
  default `whichref: cluster`.
- `--force` -- overwrite a `clusters` directory from a previous run.

## Output layout

Everything lives under the `--working-dir` you gave to `index`:

```text
out/
  index/<aligner>/            # built once, by 'whichref index'
  alignments/
    <aligner>/
      <basename>.bam           # per-file, from 'whichref align'
      <basename>.parquet
      <aligner>.bam             # merged, from 'whichref merge-align'
      <aligner>.bam.bai
      <aligner>.parquet
    index.html                 # merge-align's summary report
  clusters/
    <aligner>.parquet
    jaccard-heatmaps/
    coverage-dot-plots/
    index.html                 # the final report, from 'whichref cluster'
```

Each step also records the exact command and parameters it was run with,
as a `.toml` file alongside its output (`index/params.toml`,
`alignments/params/align-<timestamp>.toml` -- one per `align` call,
`alignments/merge-align-params.toml`, `clusters/params.toml`).
