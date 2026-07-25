# LLM File Assistant

## Part A - Core File System Tools

This project now includes a reusable file system utility module for reading,
listing, writing, and searching document content.

### Implemented utilities

- `read_file(filepath)` for TXT/PDF/DOCX parsing
- `list_files(directory, extension=None)` for recursive file discovery
- `write_file(filepath, content)` for UTF-8 writes with directory creation
- `search_in_file(filepath, keyword)` for case-insensitive keyword matching

### Running tests

```bash
pytest -q
```

### Notes

The module is designed to be easy to extend for future LLM integration and tool-calling workflows.
