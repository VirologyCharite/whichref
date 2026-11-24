from __future__ import annotations

from whichref.aligners.base import Aligner
from whichref.aligners.bowtie2 import Bowtie2Aligner
from whichref.aligners.bwa import BwaAlnAligner, BwaMem2Aligner, BwaMemAligner

ALIGNERS: dict[str, type[Aligner]] = {
    "bowtie2": Bowtie2Aligner,
    "bwa-mem": BwaMemAligner,
    "bwa-mem2": BwaMem2Aligner,
    "bwa-aln": BwaAlnAligner,
}

DEFAULT_ALIGNERS = ["bowtie2", "bwa-mem"]
