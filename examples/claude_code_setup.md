# Claude Code Setup

1. Install Neural Cortex MCP:
   ```bash
   pip install "neural-cortex-mcp[vectors] @ git+https://github.com/asstt765/neural-cortex-mcp.git"
   neural-cortex download-model
   ```
   *(Or `pip install git+https://github.com/asstt765/neural-cortex-mcp.git` for zero-dependency FTS5 + Graph mode.)*

2. Register the MCP server with Claude Code:
   ```bash
   claude mcp add neural-cortex -- neural-cortex-mcp
   ```

3. Verify inside Claude Code or your terminal:
   ```bash
   claude mcp list
   neural-cortex doctor
   ```

4. Optional: add a `CLAUDE.md` rule in your repository so Claude recalls and persists architectural decisions automatically:
   ```markdown
   - At the start of complex tasks, call `neural_recall` with the task keywords.
   - After fixing non-trivial bugs or making architectural decisions, call `neural_remember` and `neural_connect`.
   ```
