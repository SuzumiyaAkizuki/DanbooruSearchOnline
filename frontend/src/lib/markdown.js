// 安全轻量的 Markdown 渲染器（仅用于可信配置 ui_text.yaml，依然严格做 HTML 转义防 XSS）

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function safeUrl(raw) {
  const trimmed = String(raw || '').trim()
  if (/^(https?:\/\/|\/|mailto:)/i.test(trimmed)) {
    return trimmed.replace(/"/g, '%22')
  }
  return '#'
}

function renderInline(line) {
  let out = escapeHtml(line)
  // 行内代码
  out = out.replace(/`([^`]+)`/g, '<code>$1</code>')
  // 粗体
  out = out.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
  // 链接 [label](url)
  out = out.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
    const href = safeUrl(url)
    const external = /^https?:\/\//i.test(href)
    return `<a href="${href}"${external ? ' target="_blank" rel="noopener noreferrer"' : ''}>${label}</a>`
  })
  return out
}

export function renderMarkdown(md) {
  const lines = String(md || '').replace(/\r\n/g, '\n').split('\n')
  const html = []
  let inCode = false
  let codeLines = []
  let inList = false

  const closeList = () => {
    if (inList) {
      html.push('</ul>')
      inList = false
    }
  }

  for (const rawLine of lines) {
    const trimmed = rawLine.trim()
    if (trimmed.startsWith('```')) {
      closeList()
      if (inCode) {
        html.push(`<pre><code>${escapeHtml(codeLines.join('\n'))}</code></pre>`)
        codeLines = []
        inCode = false
      } else {
        inCode = true
      }
      continue
    }
    if (inCode) {
      codeLines.push(rawLine)
      continue
    }
    if (!trimmed) {
      closeList()
      continue
    }
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/)
    if (hMatch) {
      closeList()
      const level = Math.min(4, hMatch[1].length)
      html.push(`<h${level}>${renderInline(hMatch[2])}</h${level}>`)
      continue
    }
    const liMatch = trimmed.match(/^[-*]\s+(.+)$/)
    if (liMatch) {
      if (!inList) {
        html.push('<ul>')
        inList = true
      }
      html.push(`<li>${renderInline(liMatch[1])}</li>`)
      continue
    }
    closeList()
    html.push(`<p>${renderInline(trimmed)}</p>`)
  }

  closeList()
  if (inCode && codeLines.length) {
    html.push(`<pre><code>${escapeHtml(codeLines.join('\n'))}</code></pre>`)
  }
  return html.join('\n')
}
