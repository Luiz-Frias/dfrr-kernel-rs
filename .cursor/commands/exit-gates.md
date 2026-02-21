# exit criteria
gates for implementation:
- `just pc-full` until all gates are green

## **only exception**
when just isn't installed fallback to both:
- `uv run pre-commit run --all-files`
- `uv run pre-commit run --all-files --hook-type=pre-push`
