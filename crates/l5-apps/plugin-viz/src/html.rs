//! HTML launcher generators pointing at the interactive WebGL viewer (`docs/viz/index.html?case=<id>`).

use std::fs;
use std::path::Path;

use crate::scene::VizScene;
use crate::VizPluginError;

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Builds a viewer deep-link URL of the form `<viewer_path>?case=<encoded_id>`.
pub fn viewer_url(viewer_path: &str, case_id: &str) -> String {
    let sep = if viewer_path.contains('?') { '&' } else { '?' };
    format!("{viewer_path}{sep}case={}", url_encode_component(case_id))
}

/// Renders a lightweight HTML redirect/launcher page targeting `docs/viz/index.html?case=<id>`.
pub fn render_gallery_launcher_html(scene: &VizScene, viewer_rel_path: &str) -> String {
    let target = viewer_url(viewer_rel_path, &scene.id);
    let title = html_escape(&scene.title);
    let badge = html_escape(&scene.summary.badge);
    let cmd = html_escape(&scene.summary.example_cmd);
    let target_esc = html_escape(&target);
    let dim_tag = format!("{}D", scene.dimension);
    let cat = html_escape(&scene.category);

    format!(
        r#"<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} — Rustulation Interactive Viewer</title>
  <meta http-equiv="refresh" content="0; url={target_esc}" />
  <style>
    body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0f172a; color:#f8fafc; display:flex; min-height:100vh; align-items:center; justify-content:center; padding:24px; }}
    .card {{ max-width:560px; width:100%; background:#1e293b; border:1px solid #334155; border-radius:14px; padding:24px; box-shadow:0 20px 50px rgba(0,0,0,0.4); }}
    .pills {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:10px; }}
    .pill {{ font-size:12px; font-weight:700; padding:3px 10px; border-radius:999px; background:#1d4ed8; color:#eff6ff; }}
    .pill.ok {{ background:#047857; color:#ecfdf5; }}
    h1 {{ margin:0 0 10px; font-size:18px; }}
    p {{ margin:0 0 14px; font-size:13px; color:#cbd5e1; line-height:1.6; }}
    code {{ display:block; background:#0f172a; padding:8px 10px; border-radius:8px; font-size:12px; color:#93c5fd; margin-bottom:16px; overflow-x:auto; }}
    a.btn {{ display:inline-block; background:#2563eb; color:#fff; text-decoration:none; padding:9px 16px; border-radius:8px; font-weight:600; font-size:13px; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="pills">
      <span class="pill">{cat} · {dim_tag}</span>
      <span class="pill ok">{badge}</span>
    </div>
    <h1>{title}</h1>
    <p>正在打开仿真锈 (Rustulation) 交互式 2D/3D WebGL 可视化浏览器…</p>
    <code>{cmd}</code>
    <a class="btn" href="{target_esc}">立即进入 3D/2D 交互式视图 →</a>
  </div>
</body>
</html>
"#
    )
}

/// Renders a standalone summary card HTML page with Model / Computed / Reference details
/// and a direct button launching `docs/viz/index.html?case=<id>`.
pub fn render_standalone_scene_html(scene: &VizScene, viewer_rel_path: &str) -> String {
    let target = viewer_url(viewer_rel_path, &scene.id);
    let title = html_escape(&scene.title);
    let badge = html_escape(&scene.summary.badge);
    let model = html_escape(&scene.summary.model);
    let computed = html_escape(&scene.summary.computed);
    let reference = html_escape(&scene.summary.reference);
    let cmd = html_escape(&scene.summary.example_cmd);
    let target_esc = html_escape(&target);
    let vtu_button = match &scene.summary.vtu_file {
        Some(vtu) => {
            let vtu_esc = html_escape(vtu);
            format!(
                r#"<a class="btn secondary" href="scenes/{vtu_esc}" download>下载 ParaView ({vtu_esc})</a>"#
            )
        }
        None => String::new(),
    };

    format!(
        r#"<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} — Rustulation Viz</title>
  <style>
    body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:#f8fafc; color:#0f172a; padding:28px; }}
    .wrap {{ max-width:860px; margin:0 auto; background:#fff; border:1px solid #cbd5e1; border-radius:14px; padding:24px; box-shadow:0 8px 30px rgba(15,23,42,0.06); }}
    .badge {{ display:inline-block; background:#dcfce7; color:#047857; font-size:12px; font-weight:700; padding:3px 10px; border-radius:999px; margin-bottom:10px; }}
    h1 {{ margin:0 0 14px; font-size:20px; }}
    .grid {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin-bottom:16px; }}
    .box {{ background:#f1f5f9; border:1px solid #e2e8f0; border-radius:10px; padding:12px; }}
    .box h3 {{ margin:0 0 6px; font-size:13px; color:#1d4ed8; }}
    .box p {{ margin:0; font-size:12.5px; color:#334155; line-height:1.55; }}
    code {{ display:block; background:#0f172a; color:#e2e8f0; padding:10px 12px; border-radius:8px; font-size:12px; margin-bottom:16px; overflow-x:auto; }}
    .actions {{ display:flex; gap:10px; flex-wrap:wrap; }}
    .btn {{ display:inline-block; background:#1d4ed8; color:#fff; text-decoration:none; padding:9px 16px; border-radius:8px; font-weight:600; font-size:13px; }}
    .btn.secondary {{ background:#0f172a; }}
  </style>
</head>
<body>
  <div class="wrap">
    <span class="badge">{badge}</span>
    <h1>{title}</h1>
    <div class="grid">
      <div class="box"><h3>① 模型 (Model)</h3><p>{model}</p></div>
      <div class="box"><h3>② 计算结果 (Computed)</h3><p>{computed}</p></div>
      <div class="box"><h3>③ 对标结果 (Reference)</h3><p>{reference}</p></div>
    </div>
    <code>{cmd}</code>
    <div class="actions">
      <a class="btn" href="{target_esc}">打开 2D/3D 交互式 WebGL 查看器 →</a>
      {vtu_button}
    </div>
  </div>
</body>
</html>
"#
    )
}

/// Writes the gallery redirect launcher HTML to `out_path`.
pub fn write_gallery_launcher_html(
    scene: &VizScene,
    viewer_rel_path: &str,
    out_path: impl AsRef<Path>,
) -> Result<(), VizPluginError> {
    scene.validate()?;
    let path = out_path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let html = render_gallery_launcher_html(scene, viewer_rel_path);
    fs::write(path, html)?;
    Ok(())
}

/// Writes the standalone summary card launcher HTML to `out_path`.
pub fn write_standalone_scene_html(
    scene: &VizScene,
    viewer_rel_path: &str,
    out_path: impl AsRef<Path>,
) -> Result<(), VizPluginError> {
    scene.validate()?;
    let path = out_path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let html = render_standalone_scene_html(scene, viewer_rel_path);
    fs::write(path, html)?;
    Ok(())
}
