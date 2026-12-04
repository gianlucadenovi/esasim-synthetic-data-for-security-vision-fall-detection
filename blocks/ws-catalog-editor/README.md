# Catalog editor

Edit the event catalog (YAML) and check and save it with the Event catalog block

Wire the Event catalog block's Catalog and Report outputs in. "Check and save" starts a run of the flow with the text as the catalog block's Catalog text; when the catalog is valid it is kept in the project's assets, otherwise the problems are listed. Set "Catalog node" to the id of the Event catalog node.

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-catalog-editor` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |

## Inputs

| Port | Type | Description |
|---|---|---|
| `catalog` Catalog | Files (yaml, json) |  |
| `report` Check report | Text (md) | Optional. |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `catalog_node` Catalog node | text | `"catalog"` | Id of the Event catalog node in this flow |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
