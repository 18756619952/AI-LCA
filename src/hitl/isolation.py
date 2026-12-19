from __future__ import annotations

"""Copy a Brightway project before an engine can write derived foregrounds."""

from pathlib import Path
from uuid import uuid4

from .io import write_json
from .schema import utc_now


def copy_brightway_project(source_project: str, output_dir: Path) -> str:
    import bw2data as bd
    if source_project not in bd.projects:
        raise ValueError('source Brightway project does not exist')
    name = 'hitl_isolated_' + uuid4().hex
    bd.projects.set_current(source_project)
    source_directory = str(bd.projects.dir)
    bd.projects.copy_project(name, switch=True)
    write_json(output_dir / 'brightway_isolation.json', {
        'source_project': source_project, 'source_directory': source_directory,
        'execution_project': name, 'execution_directory': str(bd.projects.dir),
        'created_at': utc_now(), 'derived_foreground_writes_allowed_only_in_copy': True,
        'licensed_background_database_not_exported_in_result_package': True,
    }, overwrite=False)
    return name
