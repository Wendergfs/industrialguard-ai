import { useEffect, useRef, useState } from 'react'

const models = [
  { id: 'padim', name: 'PaDiM', note: 'Gaussian feature modeling', available: true },
  { id: 'patchcore', name: 'PatchCore', note: 'Nearest-neighbor patches', available: false },
  { id: 'efficientad', name: 'EfficientAD', note: 'Fast student-teacher model', available: false },
]

function BrandMark() {
  return (
    <div className="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 32 32" fill="none">
        <path d="M16 2.75 27.5 9.4v13.2L16 29.25 4.5 22.6V9.4L16 2.75Z" />
        <path d="m16 9 6 3.5v7L16 23l-6-3.5v-7L16 9Z" />
        <path d="M16 2.75V9m11.5.4L22 12.5M27.5 22.6 22 19.5M16 29.25V23M4.5 22.6 10 19.5M4.5 9.4 10 12.5" />
      </svg>
    </div>
  )
}

function Icon({ name, size = 18 }) {
  const paths = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="1.5" /><rect x="14" y="3" width="7" height="7" rx="1.5" /><rect x="3" y="14" width="7" height="7" rx="1.5" /><rect x="14" y="14" width="7" height="7" rx="1.5" /></>,
    scan: <><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3" /><path d="M4 12h16" /></>,
    chart: <><path d="M4 19V5M4 19h17" /><path d="m7 15 4-4 3 2 6-7" /></>,
    settings: <><circle cx="12" cy="12" r="3" /><path d="m19.4 15 .1.1 1.4 1.1-1.4 2.4-1.7-.7a8 8 0 0 1-1.6.9l-.3 1.8h-2.8l-.3-1.8a8 8 0 0 1-1.6-.9l-1.7.7-1.4-2.4 1.4-1.1A7 7 0 0 1 7.2 13l-1.8-.4v-2.8l1.8-.3a8 8 0 0 1 .8-1.7L6.9 6.2l2.4-1.4 1.1 1.4a8 8 0 0 1 1.8-.4l.3-1.8h2.8l.3 1.8a8 8 0 0 1 1.7.8l1.6-.9 1.4 2.4-1.4 1.1a8 8 0 0 1 .4 1.8l1.8.3v2.8l-1.8.3a8 8 0 0 1-.4 1.8Z" /></>,
    upload: <><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5" /><path d="M5 14v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4" /></>,
    image: <><rect x="3" y="3" width="18" height="18" rx="2" /><circle cx="8.5" cy="8.5" r="1.5" /><path d="m21 15-5-5L5 21" /></>,
    close: <><path d="m18 6-12 12M6 6l12 12" /></>,
    arrow: <><path d="M5 12h14m-6-6 6 6-6 6" /></>,
    check: <><path d="m5 12 4 4L19 6" /></>,
    info: <><circle cx="12" cy="12" r="9" /><path d="M12 11v5m0-8h.01" /></>,
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
}

function App() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [model, setModel] = useState('padim')
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [connection, setConnection] = useState({ ready: false, checking: true, message: '' })
  const [result, setResult] = useState(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [analysisError, setAnalysisError] = useState('')
  const [benchmark, setBenchmark] = useState(null)
  const inputRef = useRef(null)

  useEffect(() => {
    let active = true
    async function refreshConnection() {
      try {
        const response = await fetch('/api/health')
        const data = await response.json()
        if (active) setConnection({ ready: data.status === 'ready', checking: false, message: data.message || '' })
      } catch {
        if (active) setConnection({ ready: false, checking: false, message: 'Start the local inference API to enable analysis.' })
      }
    }
    refreshConnection()
    const interval = window.setInterval(refreshConnection, 4000)
    return () => { active = false; window.clearInterval(interval) }
  }, [])

  useEffect(() => {
    let active = true
    fetch('/api/benchmark')
      .then((response) => {
        if (!response.ok) throw new Error('Benchmark unavailable')
        return response.json()
      })
      .then((data) => { if (active) setBenchmark(data) })
      .catch(() => { if (active) setBenchmark(null) })
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (!file) {
      setPreview('')
      return undefined
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function acceptFile(candidate) {
    setError('')
    if (!candidate) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(candidate.type)) {
      setFile(null)
      setResult(null)
      setError('Choose a JPG, PNG, or WebP image.')
      return
    }
    if (candidate.size > 20 * 1024 * 1024) {
      setFile(null)
      setResult(null)
      setError('This image is larger than 20 MB. Choose a smaller file.')
      return
    }
    setFile(candidate)
    setResult(null)
    setAnalysisError('')
  }

  function handleDrop(event) {
    event.preventDefault()
    setDragging(false)
    acceptFile(event.dataTransfer.files?.[0])
  }

  async function analyzeImage() {
    if (!file || !connection.ready || analyzing) return
    setAnalyzing(true)
    setAnalysisError('')
    setResult(null)
    const form = new FormData()
    form.append('file', file)
    form.append('model', model)
    form.append('dataset', 'mpdd')
    form.append('category', 'bracket_black')
    try {
      const response = await fetch('/api/predict', { method: 'POST', body: form })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'The inference request failed.')
      setResult(data)
    } catch (requestError) {
      setAnalysisError(requestError.message || 'Could not reach the inference API.')
      if (requestError instanceof TypeError) {
        setConnection({ ready: false, checking: false, message: 'The local inference API could not be reached.' })
      }
    } finally {
      setAnalyzing(false)
    }
  }

  const selectedModel = models.find((item) => item.id === model)

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#workspace" aria-label="IndustrialGuard AI home">
          <BrandMark />
          <span className="brand-copy"><strong>IndustrialGuard</strong><small>AI INSPECTION</small></span>
        </a>

        <div className="nav-caption">WORKSPACE</div>
        <nav className="main-nav" aria-label="Main navigation">
          <a className="nav-link" href="#workspace"><Icon name="grid" /><span>Overview</span></a>
          <a className="nav-link active" href="#inspection" aria-current="page"><Icon name="scan" /><span>New inspection</span><span className="nav-dot" /></a>
          <a className="nav-link disabled-link" href="#recent" aria-disabled="true" title="Available after inspection history is connected"><Icon name="chart" /><span>Inspection history</span><span className="soon-label">SOON</span></a>
        </nav>

        <div className="sidebar-bottom">
          <div className="connection-card">
            <span className="connection-icon"><Icon name="info" size={16} /></span>
            <div><strong>Inference service</strong><span><i className={connection.ready ? 'service-dot online' : 'service-dot'} />{connection.checking ? 'Checking...' : connection.ready ? 'Connected' : 'Not ready'}</span></div>
          </div>
          <button className="nav-link settings-link" type="button" disabled><Icon name="settings" /><span>Settings</span></button>
          <div className="sidebar-footer"><span className="footer-avatar">IG</span><div><strong>Local workspace</strong><small>Research environment</small></div></div>
        </div>
      </aside>

      <main id="workspace" className="main-content">
        <header className="topbar">
          <div className="breadcrumbs"><span>Workspace</span><span className="crumb-divider">/</span><strong>New inspection</strong></div>
          <div className="topbar-meta"><span className="local-pill"><i /> LOCAL ENVIRONMENT</span><span className="topbar-separator" /><span className="version-label">v0.1 · Research preview</span></div>
        </header>

        <div className="content-wrap" id="inspection">
          <section className="page-heading">
            <div>
              <div className="eyebrow"><span className="eyebrow-line" /> VISUAL QUALITY CONTROL</div>
              <h1>Inspect a component</h1>
              <p>Upload a product image to prepare an anomaly inspection.</p>
            </div>
            <div className="step-indicator" aria-label="Step 1 of 2"><span className="step-number">01</span><span className="step-copy"><strong>Image &amp; model</strong><small>Step 1 of 2</small></span><span className="step-progress"><i /></span></div>
          </section>

          <div className="workspace-grid">
            <section className="panel image-panel" aria-labelledby="image-title">
              <div className="panel-heading">
                <div className="panel-title-wrap"><span className="panel-icon"><Icon name="image" /></span><div><h2 id="image-title">Product image</h2><p>Choose a clear image of the component to inspect.</p></div></div>
                <span className="required-label">REQUIRED</span>
              </div>

              {!file ? (
                <div className={`dropzone ${dragging ? 'dragging' : ''}`} onDragEnter={(event) => { event.preventDefault(); setDragging(true) }} onDragOver={(event) => event.preventDefault()} onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }} onDrop={handleDrop}>
                  <input ref={inputRef} className="visually-hidden" type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => acceptFile(event.target.files?.[0])} aria-label="Choose an image file" />
                  <div className="upload-illustration"><div className="illustration-frame"><Icon name="image" size={27} /><span className="illustration-plus">+</span></div><span className="upload-arrow"><Icon name="upload" size={19} /></span></div>
                  <h3>Drop your image here</h3>
                  <p>or <button className="text-button" type="button" onClick={() => inputRef.current?.click()}>browse files</button> from your device</p>
                  <div className="file-specs"><span>JPG</span><span>PNG</span><span>WEBP</span><i />Up to 20 MB</div>
                </div>
              ) : (
                <div className="preview-box">
                  <div className="preview-topline"><span className="file-status"><Icon name="check" size={15} /> IMAGE READY</span><button className="icon-button" type="button" onClick={() => { setFile(null); setResult(null); if (inputRef.current) inputRef.current.value = '' }} aria-label="Remove selected image"><Icon name="close" /></button></div>
                  <div className="preview-image-wrap"><img className="preview-image" src={preview} alt={`Preview of ${file.name}`} /></div>
                  <div className="file-info"><span className="file-type-icon"><Icon name="image" /></span><div className="file-name"><strong>{file.name}</strong><small>{(file.size / 1024 / 1024).toFixed(2)} MB · Stored in this browser session</small></div><button className="replace-button" type="button" onClick={() => inputRef.current?.click()}>Replace</button><input ref={inputRef} className="visually-hidden" type="file" accept="image/jpeg,image/png,image/webp" onChange={(event) => acceptFile(event.target.files?.[0])} aria-label="Replace selected image" /></div>
                </div>
              )}
              {error && <p className="error-message" role="alert">{error}</p>}
              <div className="privacy-note"><span className="privacy-lock">⌑</span><span>{connection.ready ? 'Your image is sent to the local API on this computer and is not stored.' : 'Your image stays in this browser until the local inference API is ready.'}</span></div>
            </section>

            <section className="panel model-panel" aria-labelledby="model-title">
              <div className="panel-heading">
                <div className="panel-title-wrap"><span className="panel-icon model-icon">01</span><div><h2 id="model-title">Detection model</h2><p>Select a model for anomaly detection.</p></div></div>
                <span className="required-label">REQUIRED</span>
              </div>
              <div className="model-list" role="radiogroup" aria-label="Select a detection model">
                {models.map((item) => <button type="button" key={item.id} role="radio" aria-checked={model === item.id} disabled={!item.available} className={`model-option ${model === item.id ? 'selected' : ''} ${!item.available ? 'unavailable' : ''}`} onClick={() => setModel(item.id)}><span className="radio-dot"><i /></span><span className="model-option-copy"><strong>{item.name}</strong><small>{item.note}</small></span><span className="model-tag">{item.available ? 'SUPPORTED' : 'LATER'}</span></button>)}
              </div>
              <div className="dataset-selection"><span><small>DATASET</small><strong>MPDD</strong></span><span><small>CATEGORY</small><strong>bracket_black</strong></span></div>
              <div className="model-footnote"><Icon name="info" size={15} /><span>The first connected workflow is PaDiM for MPDD bracket_black. Other model checkpoints can be added later.</span></div>
              <div className="selection-summary"><span className="summary-check"><Icon name={connection.ready ? 'check' : 'info'} size={15} /></span><span><small>SELECTED MODEL</small><strong>{selectedModel.name}</strong></span><span className="summary-note">{connection.checking ? 'Checking service' : connection.ready ? 'Ready to analyze' : 'Model checkpoint needed'}</span></div>
            </section>
          </div>

          <section className="next-step-panel">
            <div className="next-step-copy"><span className="next-step-icon"><Icon name="scan" /></span><div><strong>Ready to prepare your inspection?</strong><span>{file ? `${file.name} is selected with ${selectedModel.name}.` : 'Add a product image and choose a model to continue.'}</span></div></div>
            <button className="analyze-button" type="button" disabled={!file || !connection.ready || analyzing} onClick={analyzeImage}>{analyzing ? 'Analyzing...' : 'Analyze image'} <Icon name="arrow" size={17} /></button>
          </section>

          {benchmark && <section className="benchmark-panel" aria-labelledby="benchmark-title">
            <div className="benchmark-heading"><div><div className="eyebrow"><span className="eyebrow-line" /> RECORDED MODEL WORK</div><h2 id="benchmark-title">PaDiM · MPDD bracket_black</h2><p>Historical test-set result · {benchmark.environment?.gpu || 'GPU'} · {benchmark.experiment?.test_samples} test images</p></div><span className="benchmark-tag">RESEARCH BASELINE</span></div>
            <div className="benchmark-metrics">
              <div><small>IMAGE AUROC</small><strong>{benchmark.metrics.image_auroc.toFixed(3)}</strong></div>
              <div><small>PIXEL AUROC</small><strong>{benchmark.metrics.pixel_auroc.toFixed(3)}</strong></div>
              <div className="benchmark-limitation"><small>IMAGE RECALL</small><strong>{(benchmark.metrics.image_recall * 100).toFixed(1)}%</strong><span>Detected {benchmark.metrics.image_tp} of {benchmark.metrics.image_tp + benchmark.metrics.image_fn} defective test images at the recorded threshold.</span></div>
              <div className="benchmark-limitation"><small>SEGMENTATION DICE</small><strong>{benchmark.metrics.segmentation_dice.toFixed(3)}</strong><span>Localization needs substantial improvement on this baseline.</span></div>
            </div>
            <p className="benchmark-note">These metrics describe the recorded benchmark, not a prediction for your uploaded image. The run artifacts are not in this checkout, so live analysis stays disabled until its checkpoint is provided.</p>
          </section>}

          {analysisError && <div className="analysis-error" role="alert">{analysisError}</div>}
          {result && <section className="panel result-panel" aria-live="polite"><div className="result-heading"><div><div className="eyebrow"><span className="eyebrow-line" /> INSPECTION RESULT</div><h2>Anomaly analysis</h2><p>{result.dataset.toUpperCase()} · {result.category} · {result.model}</p></div><span className={`result-badge ${result.prediction}`}>{result.prediction === 'anomaly' ? 'Anomaly detected' : 'No anomaly detected'}</span></div><div className="result-score"><span><small>IMAGE SCORE</small><strong>{result.image_score.toFixed(4)}</strong></span><span><small>IMAGE THRESHOLD</small><strong>{result.image_threshold.toFixed(4)}</strong></span><span className="score-note">Validation calibrated</span></div><div className="result-images"><figure><img src={result.overlay_image} alt="Anomaly heatmap overlaid on the inspected image" /><figcaption>Heatmap overlay</figcaption></figure><figure><img src={result.predicted_mask} alt="Pixels above the calibrated anomaly threshold" /><figcaption>Thresholded anomaly regions</figcaption></figure></div></section>}
          <div className={`integration-notice ${connection.ready ? 'connected-notice' : ''}`}><span className="notice-mark"><Icon name={connection.ready ? 'check' : 'info'} size={16} /></span><p><strong>{connection.ready ? 'Inference API connected.' : 'Analysis is not ready yet.'}</strong> {connection.ready ? 'PaDiM is loaded for MPDD bracket_black.' : connection.message || 'Start the API and configure its PaDiM checkpoint to enable analysis.'}</p><a href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">API status <Icon name="arrow" size={14} /></a></div>
          <footer className="page-footer"><span>INDUSTRIALGUARD AI <i /> VISUAL INSPECTION RESEARCH</span><span>MPDD · MVTEC AD</span></footer>
        </div>
      </main>
    </div>
  )
}

export default App
