let ready = false;

window.onerror = (e) => {
	alert(e.message + '\n\n' + e.toString());
}

document.body.addEventListener("click", async () => {
	if (ready) return;

	const s = await navigator.mediaDevices?.getUserMedia({ video: { facingMode: 'environment' } })
	alert("!!!");
	video.srcObject = s;
	videoTrack = s.getVideoTracks()[0];
	placeholder.style.display = 'none';

	document.body.requestFullscreen();
	ready = true;
});

const video = document.getElementById('video');
const placeholder = document.getElementById('placeholder');
const focusRing = document.getElementById('focusRing');
const shutterInner = document.getElementById('shutterInner');
const thumbImg = document.getElementById('thumbImg');
const flashBtn = document.getElementById('flashBtn');
let mode = 'Photo', flash = false, videoTrack = null;

async function setTorch(state = !flash) {
	await videoTrack?.applyConstraints({ advanced: [{ torch: flash }] });
}

document.getElementById('viewfinder').onclick = (e) => {
	if (e.target.closest('.zoom-bar')) return;
	const rect = e.currentTarget.getBoundingClientRect();
	focusRing.style.left = (e.clientX - rect.left) + 'px';
	focusRing.style.top = (e.clientY - rect.top) + 'px';
	focusRing.style.display = 'block';
};

document.getElementById('zoomBar').onclick = (e) => {
	if (!e.target.dataset.z) return;
	document.querySelectorAll('.zoom-btn').forEach(b => b.classList.remove('active'));
	e.target.classList.add('active');
	video.style.transform = `scale(${e.target.dataset.z})`;
};

document.getElementById('modes').onclick = (e) => {
	if (!e.target.classList.contains('mode-btn')) return;
	document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
	e.target.classList.add('active');
	mode = e.target.textContent;
	recording = false;
	shutterInner.className = 'shutter-inner' + (mode === 'Video' ? ' video' : '');
};

document.getElementById('shutterBtn').onclick = () => {
	if (mode === 'Video') {
		recording = !recording;
		shutterInner.classList.toggle('recording', recording);
		return;
	}
	const c = Object.assign(document.createElement('canvas'), { width: 360, height: 640 });
	const ctx = c.getContext('2d');
	if (videoTrack) ctx.drawImage(video, 0, 0, 360, 640);
	else { ctx.fillStyle = '#1e293b'; ctx.fillRect(0, 0, 360, 640); }
	thumbImg.src = c.toDataURL();
	thumbImg.style.display = 'block';
};
