# Working on ComfyUI-MNodes

- Read [ARCHITECTURE.md](ARCHITECTURE.md) for module ownership, node contracts, execution flow, and cache lifetime.
- Keep media file-backed between stages. Decode at the point of use and limit reads to the required window.
- Keep changes focused and preserve existing node IDs and socket contracts unless the task calls for a change.
- Restart ComfyUI only when the user explicitly asks for a restart.
- Prefer focused existing tests. Add a test when requested or when it covers a specific regression the suite would otherwise miss.
- Use small local fixtures for routine checks. Skip waiting on downloads or full generations unless the result is needed for the task or the user asks you to monitor them.
