# Labelled frame gallery

Frames with their labels drawn, filterable by event, class, source and condition

Wire in the Previews of the Scene simulator, the Auto-labeller or the Real data block (images plus previews/gallery.jsonl). Click a frame to open it large with its metadata.

An [EsaSim](https://esacode.com/) blueprint block: a view that draws in the browser, in JavaScript (`frontend.js`, `function render(ctx)`).

| | |
|---|---|
| Block | `ws-labelled-frame-gallery` · version 1 |
| Workspace | Gianluca De Novi's workspace |
| Author | Gianluca De Novi |

## Inputs

| Port | Type | Description |
|---|---|---|
| `images` Previews | Files (jpg, png, webp, jsonl) | Several connections. |

## Settings

| Key | Type | Default | Description |
|---|---|---|---|
| `size` Tile size | select | `"medium"` |  |

## Use it in EsaSim

In a workspace, open **Projects > Blocks > New block**, choose this kind of block, copy the ports and settings above and paste the code; or ask an AI assistant connected to EsaSim (MCP) to create it from this folder.
