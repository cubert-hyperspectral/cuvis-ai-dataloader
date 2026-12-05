<!-- codegraph:start -->
## Code graph (codegraph)

This repo is indexed locally with [codegraph](https://github.com/colbymchenry/codegraph) (MIT). The
index lives in `.codegraph/` inside each checkout, and git ignores it.

Setup, once per machine:

- `npm i -g @colbymchenry/codegraph@1.6.7`
- set `DO_NOT_TRACK=1` as a user environment variable, so codegraph sends no telemetry
- register `codegraph serve --mcp --no-telemetry` as an MCP server named `codegraph` in your MCP
  client, with `DO_NOT_TRACK=1` and `CODEGRAPH_MCP_TOOLS=explore,node,search,callers,impact` in its
  environment (without that list the server offers only `codegraph_explore`)
- in each checkout or worktree: `codegraph init --local-only`

Use it like this:

- Before editing a function, class or method, run `codegraph impact <symbol>` (MCP tool
  `codegraph_impact`) and look at its dependents. Before a commit, do the same for the symbols your
  diff touches.
- The MCP server keeps the index of its own checkout fresh. Before a CLI query, or an MCP query on
  another checkout, run `codegraph sync` in that checkout.
- `codegraph callers <symbol>` lists the call sites. Renames go through it plus a text search;
  codegraph has no rename tool.
- `codegraph explore "<question>"` answers questions about how a part of the code works.
- codegraph does not see QML usage, gRPC calls between repos, or class names written as strings in
  YAML pipelines and manifests. Use grep for those.
- Zero callers does not prove a symbol is unused. Confirm with grep before deleting anything.
- Without codegraph installed, do the same checks with grep.
<!-- codegraph:end -->
