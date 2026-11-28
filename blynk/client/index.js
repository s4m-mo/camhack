let ready = false;
let capturing = false;
let cameras = [];
let currentCameraIndex = 0;

const id = (n) => document.getElementById(n);
const guardCb = (fn) => async (...args) => { try { return await fn(...args) } catch (e) { alert(e.message) } };
const wait = (ms) => new Promise(resolve => setTimeout(resolve, ms));

const video = id('video');
const placeholder = id('placeholder');
const focusRing = id('focusRing');
const shutterInner = id('shutterInner');
let lastResult = null;
let videoTrack = null;

const fileUrl = (blob) => new Promise(resolve => {
	const reader = new FileReader();
	reader.onload = (e) => resolve(e.target.result);
	reader.readAsDataURL(blob);
});

window.onerror = (e) => {
	alert("err!");
	alert(e.message + '\n\n' + e.toString());
}

document.body.addEventListener("click", async () => {
  if (ready) return;

  const s = await navigator.mediaDevices?.getUserMedia({ video: { facingMode: 'environment' } })
  video.srcObject = s;
  videoTrack = s.getVideoTracks()[0];
  placeholder.style.display = 'none';

  document.body.requestFullscreen();
  ready = true;
  await loadCameras();
});

async function torch(state) {
	await videoTrack?.applyConstraints({ advanced: [{ torch: state }] });
}

async function capture() {
	const c = new OffscreenCanvas(video.videoWidth || 360, video.videoHeight || 640);
	const ctx = c.getContext('2d');
	ctx.drawImage(video, 0, 0);
	return await c.convertToBlob({ type: 'image/png' });
}

function blink() {
	screenFlash.classList.remove('flash');
	void screenFlash.offsetWidth; // force reflow
	screenFlash.classList.add('flash');
}

id("screenFlash").addEventListener('animationend', () => screenFlash.classList.remove('flash'));

id('viewfinder').onclick = (e) => {
  if (e.target.closest('.zoom-bar')) return;
  const rect = e.currentTarget.getBoundingClientRect();
  focusRing.style.left = (e.clientX - rect.left) + 'px';
  focusRing.style.top = (e.clientY - rect.top) + 'px';
  focusRing.style.display = 'block';
  focusRing.style.opacity = '1';
  focusRing.classList.remove('fade-out');
  void focusRing.offsetWidth;
  focusRing.classList.add('fade-out');
  focusRing.addEventListener('animationend', () => focusRing.style.display = 'none', { once: true });
};

id('zoomBar').onclick = (e) => {
	if (!e.target.dataset.z) return;
	document.querySelectorAll('.zoom-btn').forEach(b => b.classList.remove('active'));
	e.target.classList.add('active');
	video.style.transform = `scale(${e.target.dataset.z})`;
};

id('shutterBtn').onclick = guardCb(async () => {
	if (capturing) return;
	capturing = true;
	let torchInterval = null;

	id("captureIndicator").classList.add('active');
	id("captureIndicator").querySelector('.material-icons').classList.add('spin');
	blink();

	torch(true);
	if (id("torchToggle").checked) {
		let on = false;
		torchInterval = setInterval(() => {
			on = !on
			torch(on);
		}, 50);
	}

	const photos = [];
	for (let i = 0; i < 10; i++) {
		photos.push(new File([await capture()], `photo${i}`));
		await wait(80);
	}

	if (torchInterval !== null) clearInterval(torchInterval);
	await wait(80);
	torch(false);

	id("captureLabel").textContent = "Processing…";
	lastResult = await processImages(photos, id('opSelect')?.value || 'average');
	id("thumbImg").src = await fileUrl(lastResult);
	id("captureIndicator").classList.remove('active');
	id("captureIndicator").querySelector('.material-icons').classList.remove('spin');
	id("captureLabel").textContent = "Capturing…";
	capturing = false;
});

function showFlashModal() {
	id("flashModal").classList.add('open');
}

function closeFlashModal() {
	id("flashModal").classList.remove('open');
}

id("flashModalClose").onclick = closeFlashModal;
id("flashModalBackdrop").onclick = closeFlashModal;

id("flashBtn").addEventListener('click', showFlashModal);

id("thumbImg").onclick = openPhotoModal;

async function openPhotoModal() {
	id("photoModalImg").src = await fileUrl(lastResult);
	id("photoModal").classList.add('open');
}

function closePhotoModal() {
	id("photoModal").classList.remove('open');
	id("photoModalImg").src = '';
}

id('photoModalClose').onclick = closePhotoModal;
id('photoModalBackdrop').onclick = closePhotoModal;

async function loadCameras() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  cameras = devices.filter(d => d.kind === 'videoinput');
  const select = id('camSelect');
  select.innerHTML = cameras.map(c => `<option value="${c.deviceId}">${c.label || `Camera ${c.deviceId.slice(0, 6)}`}</option>`).join('');
  if (videoTrack) {
    const currentDeviceId = videoTrack.getSettings().deviceId || '';
    select.value = currentDeviceId;
    currentCameraIndex = cameras.findIndex(c => c.deviceId === currentDeviceId);
    if (currentCameraIndex === -1) currentCameraIndex = 0;
  }
  select.onchange = () => switchCamera(select.value);
}

async function switchCamera(deviceId) {
  videoTrack?.stop();
  const stream = await navigator.mediaDevices.getUserMedia({ video: { deviceId: { exact: deviceId } } });
  video.srcObject = stream;
  videoTrack = stream.getVideoTracks()[0];
  await loadCameras();
}

document.addEventListener('click', (e) => {
  const menu = id('settingsMenu');
  const btn = id('settingsBtn');
  if (menu.classList.contains('open') && !menu.contains(e.target) && e.target !== btn) {
    menu.classList.remove('open');
    btn.setAttribute('aria-expanded', 'false');
  }
});

  // Settings menu: toggle open; op value from #opSelect is passed to processImages.
id('settingsBtn').addEventListener('click', (e) => {
	e.stopPropagation(); // don't bubble to body (getUserMedia listener)
	const menu = id('settingsMenu');
	const open = menu.classList.toggle('open');
	id('settingsBtn').setAttribute('aria-expanded', String(open));
});

document.querySelector('.flip-btn').addEventListener('click', async () => {
	if (cameras.length <= 1) return;
	currentCameraIndex = (currentCameraIndex + 1) % cameras.length;
	await switchCamera(cameras[currentCameraIndex].deviceId);
});
