let ready = false;
let capturing = false;
let cameras = [];
let currentCameraIndex = 0;
let operationQueue = Promise.resolve();
let touching = false;

const MIN_PHOTOS = 40;
const WAIT_TIME = 80;
const STROBE_TIME = 150;

const id = (n) => document.getElementById(n);
const guardCb = (fn) => async (...args) => { try { return await fn(...args) } catch (e) { alert(e.message) } };
const wait = (ms) => new Promise(resolve => setTimeout(resolve, ms));
const queueOperation = (fn) => {
	const result = operationQueue.then(fn);
	operationQueue = result.catch(() => { });
	return result;
};

const video = id('video');
const placeholder = id('placeholder');
const focusRing = id('focusRing');
const shutterInner = id('shutterInner');
const resultUrls = [];
const MAX_EDGE = 1280;
let videoTrack = null;
id("thumbImg").style.display = 'none';

function waitForVideoFrame() {
	return new Promise((resolve, reject) => {
		if (video.readyState >= 2 && video.videoWidth > 0) return resolve();
		const onLoaded = () => { cleanup(); resolve(); };
		const onError = () => { cleanup(); reject(new Error('Camera stream failed to start')); };
		const cleanup = () => {
			video.removeEventListener('loadeddata', onLoaded);
			video.removeEventListener('error', onError);
		};
		video.addEventListener('loadeddata', onLoaded);
		video.addEventListener('error', onError);
	});
}

function updateMirroring() {
	const facingMode = videoTrack?.getSettings().facingMode;
	const mirrored = facingMode ? facingMode === 'user' : /front|user|selfie/i.test(videoTrack?.label || '');
	video.classList.toggle('mirrored', mirrored);
}

window.onerror = (e) => {
	alert("err!");
	alert(e.message + '\n\n' + e.toString());
}

document.body.addEventListener("click", async () => {
	if (ready) return;

	const s = await navigator.mediaDevices?.getUserMedia({ video: { facingMode: 'environment' } })
	video.srcObject = s;
	videoTrack = s.getVideoTracks()[0];
	updateMirroring();
	placeholder.style.display = 'none';

	document.body.requestFullscreen();
	ready = true;
	await loadCameras();
});

async function torch(state) {
	try {
		await videoTrack?.applyConstraints({ advanced: [{ torch: state }] });
	} catch { }
}

async function capture() {
	const w = video.videoWidth || 360;
	const h = video.videoHeight || 640;
	const scale = Math.min(1, MAX_EDGE / Math.max(w, h));
	const c = new OffscreenCanvas(Math.round(w * scale), Math.round(h * scale));
	const ctx = c.getContext('2d');
	ctx.drawImage(video, 0, 0, c.width, c.height);
	return await c.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
}

function blink() {
	screenFlash.classList.remove('flash');
	void screenFlash.offsetWidth; // force reflow
	screenFlash.classList.add('flash');
}

window.onmousedown = () => touching = true;
window.onmouseup = () => touching = false;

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
	video.style.setProperty('--zoom', e.target.dataset.z);
};

id('shutterBtn').onclick = guardCb(async () => {
	if (capturing) return;
	capturing = true;
	try {
		await queueOperation(async () => {
			let torchInterval = null;
			try {
				id("captureIndicator").classList.add('active');
				id("captureIndicator").querySelector('.material-icons').classList.add('spin');
				blink();

				await torch(true);
				if (id("torchToggle").checked) {
					let on = false;
					torchInterval = setInterval(() => {
						on = !on
						torch(on);
					}, STROBE_TIME);
				}

				const photos = [];
				let i = 0;
				while (touching || i++ < MIN_PHOTOS) {
					photos.push(new File([await capture()], `photo${i}`));
					await wait(WAIT_TIME);
				}

				if (torchInterval !== null) clearInterval(torchInterval);
				await wait(WAIT_TIME);
				id("captureLabel").textContent = "Processing…";
				await torch(false);
				resultUrls.push(URL.createObjectURL(await processImages(photos, id('opSelect')?.value || 'average')));
				id("thumbImg").style.display = '';
				id("thumbImg").src = resultUrls[resultUrls.length - 1];
			} finally {
				if (torchInterval !== null) clearInterval(torchInterval);
				await torch(false);
				id("captureIndicator").classList.remove('active');
				id("captureIndicator").querySelector('.material-icons').classList.remove('spin');
				id("captureLabel").textContent = "Capturing…";
			}
		});
	} finally {
		capturing = false;
	}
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

function renderGallery() {
	const gallery = id("photoGallery");
	gallery.innerHTML = '';
	for (const [i, url] of resultUrls.entries()) {
		const item = document.createElement('div');
		item.style.cssText = 'position: relative; display: flex; max-width: 100%;';

		const img = document.createElement('img');
		img.className = 'modal-img';
		img.src = url;
		item.appendChild(img);

		const download = document.createElement('a');
		download.className = 'icon-btn';
		download.href = url;
		download.download = `photo${i + 1}.jpg`;
		download.setAttribute('aria-label', `Download photo ${i + 1}`);
		download.style.cssText = 'position: absolute; top: 8px; right: 8px; z-index: 1; color: #fff; text-decoration: none;';
		download.innerHTML = '<span class="material-icons" aria-hidden="true">sim_card_download</span>';
		item.appendChild(download);

		const remove = document.createElement('button');
		remove.className = 'icon-btn';
		remove.setAttribute('aria-label', `Delete photo ${i + 1}`);
		remove.style.cssText = 'position: absolute; top: 8px; right: 60px; z-index: 1; color: #fff; border: 0; cursor: pointer;';
		remove.innerHTML = '<span class="material-icons" aria-hidden="true">delete</span>';
		remove.onclick = () => {
			URL.revokeObjectURL(url);
			resultUrls.splice(i, 1);
			renderGallery();
			if (resultUrls.length) {
				id("thumbImg").style.display = '';
				id("thumbImg").src = resultUrls[resultUrls.length - 1];
			} else {
				id("thumbImg").removeAttribute('src');
				id("thumbImg").style.display = 'none';
			}
			if (!resultUrls.length) closePhotoModal();
		};
		item.appendChild(remove);

		gallery.appendChild(item);
	}
}

function openPhotoModal() {
	if (!resultUrls.length) return;
	renderGallery();
	id("photoModal").classList.add('open');
	const gallery = id("photoGallery");
	gallery.scrollTop = gallery.scrollHeight;
}

function closePhotoModal() {
	id("photoModal").classList.remove('open');
	id("photoGallery").innerHTML = '';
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
	select.onchange = guardCb(async () => { await switchCamera(select.value); });
}

async function switchCamera(deviceId) {
	await queueOperation(async () => {
		videoTrack?.stop();
		const stream = await navigator.mediaDevices.getUserMedia({ video: { deviceId: { exact: deviceId } } });
		video.srcObject = stream;
		videoTrack = stream.getVideoTracks()[0];
		updateMirroring();
		await waitForVideoFrame();
		await loadCameras();
	});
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

document.querySelector('.flip-btn').addEventListener('click', guardCb(async () => {
	if (cameras.length <= 1) return;
	currentCameraIndex = (currentCameraIndex + 1) % cameras.length;
	await switchCamera(cameras[currentCameraIndex].deviceId);
}));
