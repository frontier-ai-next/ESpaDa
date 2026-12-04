"""Scene preparation, prompting, parsing, and VQA generation."""

from .core import (
    SceneSource,
    generate_task_annotation,
    generate_vqa_group_annotation,
    load_prompt_templates,
    load_scene_source,
    output_entries_for_task,
    output_entries_for_vqa_group,
    parse_task_response,
    parse_vqa_group_response,
    payload_for_task,
    prepare_scene_metadata,
    render_task_prompt,
    render_vqa_group_prompt,
)
from .specs import TASK_SPECS, VQA_GROUP_SPECS, TaskSpec, VqaGroupSpec


__all__ = [
    "TASK_SPECS",
    "VQA_GROUP_SPECS",
    "SceneSource",
    "TaskSpec",
    "VqaGroupSpec",
    "generate_task_annotation",
    "generate_vqa_group_annotation",
    "load_prompt_templates",
    "load_scene_source",
    "output_entries_for_task",
    "output_entries_for_vqa_group",
    "parse_task_response",
    "parse_vqa_group_response",
    "payload_for_task",
    "prepare_scene_metadata",
    "render_task_prompt",
    "render_vqa_group_prompt",
]
