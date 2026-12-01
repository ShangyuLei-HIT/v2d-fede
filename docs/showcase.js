const play = (video) => video.play().catch(() => {});

function selectButton(group, selected) {
  group.querySelectorAll('button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button === selected));
  });
}

function updateTime(video, seconds) {
  if (video.readyState >= 1 && Number.isFinite(video.duration)) {
    video.currentTime = Math.min(seconds, video.duration);
  }
}

function setClip(video, src, poster, label, time = 0) {
  video.pause();
  video.dataset.seek = String(time);
  video.poster = poster;
  video.src = src;
  video.setAttribute('aria-label', label);
  video.parentElement.querySelector('.play-media')?.setAttribute('aria-label', `播放：${label}`);
}

function restoreTime(video) {
  updateTime(video, Number(video.dataset.seek || 0));
  delete video.dataset.seek;
}

function formatTime(seconds) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
}

document.querySelectorAll('.media-frame').forEach((frame) => {
  const video = frame.querySelector('video');
  const cover = frame.querySelector('.play-media');
  const showCover = () => {
    cover.hidden = false;
    video.controls = false;
  };
  showCover();
  video.addEventListener('emptied', showCover);
  video.addEventListener('play', () => {
    cover.hidden = true;
    video.controls = true;
  });
  cover.setAttribute('aria-label', `播放：${video.getAttribute('aria-label')}`);
  cover.addEventListener('click', () => {
    video.play().catch(() => {
      cover.hidden = true;
      video.controls = true;
    });
  });
});

document.querySelectorAll('video').forEach((video) => {
  video.addEventListener('play', () => {
    const group = video.closest('[data-compare]');
    document.querySelectorAll('video').forEach((other) => {
      if (other !== video && (!group || other.closest('[data-compare]') !== group)) other.pause();
    });
  });
});

document.querySelectorAll('[data-viewer]').forEach((viewer) => {
  const switches = viewer.querySelector('[data-views]');
  const video = viewer.querySelector('video');
  const link = viewer.querySelector('[data-clip-link]');
  const title = viewer.querySelector('h3[data-title]');
  const scope = viewer.querySelector('p[data-scope]');
  const chapters = viewer.querySelector('[data-chapters]');
  const status = viewer.querySelector('[data-error]');
  let active = switches.querySelector('[aria-pressed=true]');
  let resume = false;
  switches.hidden = false;

  video.addEventListener('loadedmetadata', () => {
    restoreTime(video);
    if (resume) play(video);
    resume = false;
  });
  video.addEventListener('error', () => { status.hidden = false; });

  switches.addEventListener('click', (event) => {
    const selected = event.target.closest('button[data-src]');
    if (!selected || selected === active) return;
    const sameTimeline = selected.dataset.timeline && active.dataset.timeline === selected.dataset.timeline;
    const time = sameTimeline ? video.currentTime : 0;
    resume = Boolean(sameTimeline && !video.paused);
    active = selected;
    selectButton(switches, selected);
    status.hidden = true;
    if (title) title.textContent = selected.dataset.title;
    if (scope) scope.textContent = selected.dataset.scope;
    if (chapters) chapters.hidden = selected.dataset.timeline !== 'full';
    if (link) link.href = selected.dataset.src;
    setClip(video, selected.dataset.src, selected.dataset.poster, selected.dataset.title || `${viewer.dataset.viewer} · ${selected.textContent}`, time);
    if (time || resume) video.load();
  });

  chapters?.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-seek]');
    if (!button) return;
    if (video.readyState >= 1) updateTime(video, Number(button.dataset.seek));
    else video.dataset.seek = button.dataset.seek;
    play(video);
  });
});

const compare = document.querySelector('[data-compare]');
const master = compare.querySelector('[data-main]');
const baseline = compare.querySelector('[data-baseline]');
const angles = compare.querySelector('[data-angles]');
const controls = compare.querySelector('.controls');
const toggle = controls.querySelector('button');
const progress = controls.querySelector('input');
const clock = controls.querySelector('output');
const speed = controls.querySelector('select');
const compareError = compare.querySelector('[data-error]');
const videos = [master, baseline];
let loadingRun = 0;
let wantsPlayback = false;
let started = false;

function refreshCompare() {
  toggle.textContent = wantsPlayback ? '暂停对照' : '同步播放';
  progress.value = master.dataset.seek ?? master.currentTime;
  clock.value = `${formatTime(Number(progress.value))} / 0:26`;
}

function pausePair() {
  wantsPlayback = false;
  loadingRun += 1;
  videos.forEach((video) => video.pause());
  refreshCompare();
}

function beginPair() {
  if (master.ended) videos.forEach((video) => updateTime(video, 0));
  if (master.dataset.seek === undefined && baseline.dataset.seek === undefined) {
    updateTime(baseline, master.currentTime);
  }
  wantsPlayback = true;
  started = true;
  compareError.hidden = true;
  const currentRun = ++loadingRun;
  refreshCompare();
  Promise.all(videos.map((video) => video.play())).catch((error) => {
    if (currentRun !== loadingRun) return;
    pausePair();
    if (error.name !== 'AbortError') compareError.hidden = false;
  });
}

videos.forEach((video) => {
  video.controls = false;
  video.addEventListener('loadedmetadata', () => restoreTime(video));
  video.addEventListener('click', () => wantsPlayback ? pausePair() : beginPair());
  video.addEventListener('error', () => {
    pausePair();
    compareError.hidden = false;
  });
});
controls.hidden = false;
angles.hidden = false;
refreshCompare();

toggle.addEventListener('click', () => wantsPlayback ? pausePair() : beginPair());
master.addEventListener('timeupdate', () => {
  if (baseline.readyState >= 1 && Math.abs(baseline.currentTime - master.currentTime) > 0.12) {
    updateTime(baseline, master.currentTime);
  }
  refreshCompare();
});
master.addEventListener('ended', pausePair);
master.addEventListener('pause', () => {
  if (wantsPlayback && master.paused && master.dataset.seek === undefined) pausePair();
});
speed.addEventListener('change', () => {
  videos.forEach((video) => { video.playbackRate = Number(speed.value); });
});
progress.addEventListener('input', () => {
  const time = Number(progress.value);
  videos.forEach((video) => {
    if (video.readyState >= 1) updateTime(video, time);
    else {
      const needsLoad = video.dataset.seek === undefined;
      video.dataset.seek = String(time);
      if (needsLoad) video.load();
    }
  });
  refreshCompare();
});
angles.addEventListener('click', (event) => {
  const button = event.target.closest('button[data-angle]');
  if (!button || button.getAttribute('aria-pressed') === 'true') return;
  const time = Number(master.dataset.seek ?? master.currentTime);
  const resume = wantsPlayback;
  pausePair();
  compareError.hidden = true;
  selectButton(angles, button);
  videos.forEach((video) => {
    const variant = video === master ? 'optimized' : 'baseline';
    const stem = `media/airplane_${variant}_${button.dataset.angle}`;
    setClip(video, `${stem}.mp4`, `${stem}.jpg`, `${video.dataset.method} · ${button.textContent}`, time);
    video.playbackRate = Number(speed.value);
    if (started || time) video.preload = 'metadata';
  });
  refreshCompare();
  if (resume) beginPair();
});

const sceneFilters = document.querySelector('[data-scene-filters]');
sceneFilters.hidden = false;
sceneFilters.addEventListener('click', (event) => {
  const button = event.target.closest('button[data-filter]');
  if (!button) return;
  selectButton(sceneFilters, button);
  document.querySelectorAll('[data-scene]').forEach((scene) => {
    scene.hidden = button.dataset.filter !== 'all' && scene.dataset.scene !== button.dataset.filter;
  });
});

function openLinkedDetails() {
  const target = document.getElementById(location.hash.slice(1));
  const details = target?.closest('details');
  if (details) details.open = true;
}

openLinkedDetails();
window.addEventListener('hashchange', openLinkedDetails);
