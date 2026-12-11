(() => {
  const canvas = document.getElementById('chapter-ink-canvas');
  const context = canvas.getContext('2d');
  if (!context) return;

  const toolbar = document.getElementById('chapter-ink-toolbar');
  const tools = document.getElementById('chapter-ink-tools');
  const toggle = toolbar.querySelector('[data-ink-toggle]');
  const colorButton = toolbar.querySelector('[data-ink-color]');
  const eraserButton = toolbar.querySelector('[data-ink-eraser]');
  const undoButton = toolbar.querySelector('[data-ink-undo]');
  const redoButton = toolbar.querySelector('[data-ink-redo]');
  const clear = toolbar.querySelector('[data-ink-clear]');
  const storageKey = `basic-drone-vio:chapter-ink:${location.pathname}`;
  const colors = { black: '#111111', red: '#e53935' };
  let history = [];
  let redoHistory = [];
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey));
    // Earlier pages stored only the list of applied actions.
    if (Array.isArray(saved)) history = saved;
    if (Array.isArray(saved?.history)) history = saved.history;
    if (Array.isArray(saved?.redoHistory)) redoHistory = saved.redoHistory;
  } catch {
    // Some browsers restrict storage for local HTML files.
  }

  let drawing = false;
  let erasing = false;
  let color = 'black';
  let pointerId = null;
  let stroke = null;
  let frame = null;

  function updateTools() {
    tools.hidden = !drawing;
    toggle.setAttribute('aria-pressed', String(drawing));
    eraserButton.setAttribute('aria-pressed', String(erasing));
    colorButton.textContent = color === 'black' ? 'Чорний [R]' : 'Червоний [R]';
    undoButton.disabled = history.length === 0;
    redoButton.disabled = redoHistory.length === 0;
    clear.disabled = history.length === 0 || history.at(-1) === null;
  }

  function save() {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({ history, redoHistory }));
    } catch {
      // Drawing continues in memory if browser storage is unavailable.
    }
    updateTools();
    scheduleRender();
  }

  function drawStroke({ points, color, erasing }) {
    context.globalCompositeOperation = erasing ? 'destination-out' : 'source-over';
    context.fillStyle = context.strokeStyle = colors[color];

    const first = points[0];
    context.beginPath();
    context.arc(first.x, first.y, first.width / 2, 0, 2 * Math.PI);
    context.fill();

    let startX = first.x;
    let startY = first.y;
    for (let index = 1; index < points.length; index++) {
      const previous = points[index - 1];
      const current = points[index];
      const endX = (previous.x + current.x) / 2;
      const endY = (previous.y + current.y) / 2;
      context.lineWidth = (previous.width + current.width) / 2;
      context.beginPath();
      context.moveTo(startX, startY);
      context.quadraticCurveTo(previous.x, previous.y, endX, endY);
      if (index === points.length - 1) context.lineTo(current.x, current.y);
      context.stroke();
      startX = endX;
      startY = endY;
    }
  }

  function render() {
    frame = null;
    const scale = window.devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * scale);
    const height = Math.round(canvas.clientHeight * scale);
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, width, height);
    context.setTransform(scale, 0, 0, scale, -window.scrollX * scale, -window.scrollY * scale);
    context.lineCap = context.lineJoin = 'round';

    // A clear action hides earlier strokes while keeping them available to Undo.
    for (let index = history.lastIndexOf(null) + 1; index < history.length; index++) {
      drawStroke(history[index]);
    }
    if (stroke) drawStroke(stroke);
  }

  function scheduleRender() {
    if (frame === null) frame = requestAnimationFrame(render);
  }

  function addPoint(event) {
    const x = event.clientX + window.scrollX;
    const y = event.clientY + window.scrollY;
    const previous = stroke.points.at(-1);
    if (previous?.x === x && previous.y === y) return;

    let width = 3;
    if (stroke.erasing) {
      width = 24;
    } else if (event.pointerType === 'pen' && event.pressure > 0) {
      const targetWidth = 0.75 + 5 * event.pressure;
      width = previous ? 0.65 * previous.width + 0.35 * targetWidth : targetWidth;
    }
    stroke.points.push({ x, y, width });
  }

  function recordAction(action) {
    history.push(action);
    redoHistory.length = 0;
    save();
  }

  function finishStroke() {
    if (!stroke) return;
    const activePointer = pointerId;
    const completedStroke = stroke;
    stroke = null;
    pointerId = null;
    if (canvas.hasPointerCapture(activePointer)) canvas.releasePointerCapture(activePointer);
    recordAction(completedStroke);
  }

  function undo() {
    finishStroke();
    if (history.length === 0) return;
    redoHistory.push(history.pop());
    save();
  }

  function redo() {
    if (stroke || redoHistory.length === 0) return;
    history.push(redoHistory.pop());
    save();
  }

  function setDrawing(enabled) {
    finishStroke();
    drawing = enabled;
    canvas.classList.toggle('is-drawing', drawing);
    if (!drawing && tools.contains(document.activeElement)) toggle.focus();
    updateTools();
  }

  canvas.addEventListener('pointerdown', event => {
    if (!drawing || stroke || event.button !== 0) return;
    event.preventDefault();
    pointerId = event.pointerId;
    stroke = { color, erasing, points: [] };
    addPoint(event);
    canvas.setPointerCapture(pointerId);
    scheduleRender();
  });
  canvas.addEventListener('pointermove', event => {
    if (event.pointerId !== pointerId) return;
    const samples = event.getCoalescedEvents?.();
    for (const sample of samples?.length ? samples : [event]) addPoint(sample);
    scheduleRender();
  });
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(type, event => {
      if (event.pointerId !== pointerId) return;
      if (type === 'pointerup') addPoint(event);
      finishStroke();
    });
  }

  toggle.addEventListener('click', () => setDrawing(!drawing));
  colorButton.addEventListener('click', () => {
    color = color === 'black' ? 'red' : 'black';
    erasing = false;
    updateTools();
  });
  eraserButton.addEventListener('click', () => {
    erasing = !erasing;
    updateTools();
  });
  undoButton.addEventListener('click', undo);
  redoButton.addEventListener('click', redo);
  clear.addEventListener('click', () => {
    finishStroke();
    recordAction(null);
  });

  document.addEventListener('keydown', event => {
    if (event.altKey || event.defaultPrevented || event.isComposing) return;
    if (event.target.isContentEditable || event.target.closest?.('input, textarea, select')) return;
    const key = event.key.toLowerCase();
    if (event.ctrlKey || event.metaKey) {
      if (!drawing || (key !== 'z' && key !== 'y')) return;
      event.preventDefault();
      if (event.repeat) return;
      if (key === 'z' && !event.shiftKey) undo();
      else redo();
      return;
    }
    if (event.repeat) return;
    if (key === 'c') setDrawing(!drawing);
    if (drawing && key === 'escape') setDrawing(false);
    if (drawing && key === 'e') eraserButton.click();
    if (drawing && key === 'r') colorButton.click();
  });

  window.addEventListener('scroll', scheduleRender, { passive: true });
  window.addEventListener('resize', scheduleRender);
  toolbar.hidden = false;
  updateTools();
  scheduleRender();
})();
