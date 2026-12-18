// 同源 /web-api/* HTTP 客户端封装

async function requestJson(url, options = {}) {
  const res = await fetch(url, {
    credentials: 'same-origin',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  })
  const text = await res.text()
  let data = {}
  try {
    data = text ? JSON.parse(text) : {}
  } catch {
    data = { error: text || `HTTP ${res.status}` }
  }
  if (!res.ok) {
    const err = new Error(data.error || data.detail || `请求失败 (${res.status})`)
    err.status = res.status
    err.payload = data
    throw err
  }
  return data
}

function appendClientId(url, clientId) {
  if (!clientId) return url
  return `${url}?client_id=${encodeURIComponent(clientId)}`
}

export function fetchBootstrap(clientId = '') {
  return requestJson(appendClientId('/web-api/bootstrap', clientId), { method: 'GET' })
}

export function fetchStatus(clientId = '') {
  return requestJson(appendClientId('/web-api/status', clientId), { method: 'GET' })
}

export function notifyPresenceLeave(clientId = '') {
  if (!clientId) return
  const url = appendClientId('/web-api/presence/leave', clientId)
  if (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
    navigator.sendBeacon(url)
    return
  }
  fetch(url, { method: 'POST', credentials: 'same-origin', keepalive: true }).catch(() => {})
}

export function apiSearch(payload, signal) {
  return requestJson('/web-api/search', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  })
}

export function apiRecommendations(payload, signal) {
  return requestJson('/web-api/recommendations', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  })
}

export function apiImportPrompt(payload) {
  return requestJson('/web-api/import-prompt', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function apiWorkspaceMetadata(tags) {
  return requestJson('/web-api/workspace-metadata', {
    method: 'POST',
    body: JSON.stringify({ tags }),
  })
}

export function apiTelemetry(event, durationMs = null) {
  const body = durationMs === null ? { event } : { event, duration_ms: durationMs }
  return fetch('/web-api/telemetry', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null)
}

export function apiFeedback(payload) {
  return requestJson('/web-api/feedback', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}
