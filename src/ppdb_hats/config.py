"""Configuration settings for the pipelines.

This module declares dataclasses that hold configuration used by the
PPDB pipelines (Dask, filesystem paths and import settings).

Parts follow ``alert_archive/config.py`` in alert-archive
(https://github.com/lincc-frameworks/alert-archive, commit 68e0d6a).
"""

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path


@dataclass
class DaskConfig:
    """Configuration for Dask distributed client.

    Attributes
    ----------
    n_workers : int
        Number of worker processes.
    memory_limit : str
        Memory limit per worker (e.g. ``"16GiB"``).
    threads_per_worker : int
        Threads per worker process.
    """

    n_workers: int = 8
    memory_limit: str = "16GiB"
    threads_per_worker: int = 1


@dataclass
class PathConfig:
    """Filesystem path configuration for PPDB.

    The new pipeline keeps everything under one root::

        ppdb_v2/
        ├── landing/       parquet batches waiting to be ingested
        ├── state/         ingested log, schema-change flag, lock
        └── collections/   HATS collections; the daily runs write to the current version

    ``ppdb_lsst_dir`` and ``ppdb_hats_dir`` belong to the legacy pipeline and
    are removed once the new daily run and aggregation replace it.

    Attributes
    ----------
    root : pathlib.Path
        Root directory of the new pipeline's data.
    tmp_dir : pathlib.Path or None
        Where each run makes its temporary directory, which is also Dask's
        local directory for worker spill. Defaults to ``$LSCRATCH`` (node-local
        scratch on S3DF batch nodes) when it's set, else the system default
        (usually ``/tmp``, which can be small).
    ppdb_lsst_dir : pathlib.Path
        Legacy: root directory containing raw LSST PPDB files.
    ppdb_hats_dir : pathlib.Path
        Legacy: base directory of the legacy HATS collections.
    """

    root: Path = Path("/sdf/data/rubin/shared/lsdb_commissioning/ppdb_v2")
    tmp_dir: Path | None = field(default_factory=lambda: os.environ.get("LSCRATCH") or None)
    ppdb_lsst_dir: Path = Path("/sdf/scratch/rubin/ppdb/data/ppdb_lsstcam")
    ppdb_hats_dir: Path = Path("/sdf/data/rubin/shared/lsdb_commissioning/ppdb")

    @property
    def landing_dir(self) -> Path:
        """Directory the daily run reads new parquet batches from."""
        return self.root / "landing"

    @property
    def state_dir(self) -> Path:
        """Directory holding the pipeline state, outside the catalogs."""
        return self.root / "state"

    @property
    def collections_dir(self) -> Path:
        """Directory holding the served HATS collections and their versions."""
        return self.root / "collections"

    @property
    def dia_object_collection_dir(self) -> Path:
        """Directory containing the dia_object_collection"""
        return self.ppdb_hats_dir / "dia_object_collection"

    @property
    def weekly_dir(self) -> Path:
        """Directory where weekly imports should be stored"""
        return self.ppdb_hats_dir / "weekly"

    def __post_init__(self):
        """Ensure paths are Path objects"""
        if isinstance(self.root, str):
            self.root = Path(self.root)
        if isinstance(self.ppdb_lsst_dir, str):
            self.ppdb_lsst_dir = Path(self.ppdb_lsst_dir)
        if isinstance(self.ppdb_hats_dir, str):
            self.ppdb_hats_dir = Path(self.ppdb_hats_dir)
        if isinstance(self.tmp_dir, str):
            self.tmp_dir = Path(self.tmp_dir)


@dataclass
class ImportConfig:
    """Configuration for import pipelines.

    Attributes
    ----------
    file_reader : str
        Backend used to read input files (e.g. ``"parquet"``).
    ra_column : str
        Column name for right ascension.
    dec_column : str
        Column name for declination.
    byte_pixel_threshold : int
        Threshold (bytes) for splitting pixels.
    resume : bool
        Whether to resume an interrupted import.
    simple_progress_bar : bool
        Use a simplified progress display for non-interactive runs.
    """

    file_reader: str = "parquet"
    ra_column: str = "ra"
    dec_column: str = "dec"
    byte_pixel_threshold: int = 1 << 30  # 1 GiB; not alert-archive's row count, as PPDB rows are much wider
    resume: bool = False
    simple_progress_bar: bool = True


@dataclass
class PostProcessConfig:
    """Configuration for post-processing pipelines.

    Attributes
    ----------
    position_time_cols : tuple[str, ...]
        Columns to exclude from float32 casting (positional/time fields).
        Default includes standard RA/Dec, position errors, and MJD fields.
    """

    position_time_cols: tuple = (
        "ra",
        "dec",
        "raErr",
        "decErr",
        "x",
        "y",
        "xErr",
        "yErr",
        "midpointMjdTai",
        "radecMjdTai",
        "validityStartMjdTai",
    )


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration.

    Attributes
    ----------
    dask : DaskConfig
        Dask configuration.
    paths : PathConfig
        Filesystem path configuration.
    import_config : ImportConfig
        Import-specific configuration.
    postprocess_config : PostProcessConfig
        Post-processing configuration.
    until_date : datetime.date
        Inclusive upper bound date for files.
    margin_threshold : float
        Margin threshold in arcseconds used by default.
    """

    dask: DaskConfig
    paths: PathConfig
    import_config: ImportConfig
    postprocess_config: PostProcessConfig
    until_date: date = date.today()
    margin_threshold: float = 5


def get_default_config(**kwargs) -> PipelineConfig:
    """Return a :class:`PipelineConfig` filled with sensible defaults.

    Parameters
    ----------
    **kwargs
        Overrides for :class:`PipelineConfig` fields, e.g.
        ``paths=PathConfig(root=tmp_dir)``.

    Returns
    -------
    PipelineConfig
        Default configuration instance with Dask, path, import, and
        post-processing settings initialized.
    """
    defaults = {
        "dask": DaskConfig(),
        "paths": PathConfig(),
        "import_config": ImportConfig(),
        "postprocess_config": PostProcessConfig(),
    }
    return PipelineConfig(**(defaults | kwargs))
