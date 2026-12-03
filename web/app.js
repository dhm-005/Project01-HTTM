function toggleTheme() {
    document.body.classList.toggle('dark');
}

function toggleInspector() {
    const container = document.getElementById('mainContainer');
    const inspector = document.getElementById('inspectorPanel');
    const btn = document.getElementById('toggleInspectorBtn');

    const isHidden = inspector.classList.toggle('hidden');
    container.classList.toggle('single-col', isHidden);
    btn.classList.toggle('active', !isHidden);
}

function switchTab(tabId, btn) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.add('hidden'));
    document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
    document.getElementById(tabId).classList.remove('hidden');
    btn.classList.add('active');
}

function toggleSuggestions() {
    const banner = document.getElementById('suggestionBanner');
    const btn = document.getElementById('toggleSuggestBtn');
    const isHidden = banner.classList.toggle('hidden');
    btn.classList.toggle('active', !isHidden);
}

function useSuggestion(chipBtn) {
    const input = document.getElementById('questionInput');
    input.value = chipBtn.textContent.trim();
    input.focus();
}

function toggleSidebar() {
    const sidebar = document.getElementById('chatSidebar');
    const btn = document.getElementById('toggleSidebarBtn');
    const isCollapsed = sidebar.classList.toggle('collapsed');
    btn.classList.toggle('active', !isCollapsed);
}

// Hỗ trợ kéo chuột (drag-to-scroll) cho thanh gợi ý ngang trên máy tính
document.addEventListener('DOMContentLoaded', () => {
    const track = document.getElementById('suggestionTrack');
    if (!track) return;

    let isDown = false;
    let startX = 0;
    let scrollLeft = 0;

    track.addEventListener('mousedown', (e) => {
        isDown = true;
        startX = e.pageX - track.offsetLeft;
        scrollLeft = track.scrollLeft;
    });

    track.addEventListener('mouseleave', () => {
        isDown = false;
    });

    track.addEventListener('mouseup', () => {
        isDown = false;
    });

    track.addEventListener('mousemove', (e) => {
        if (!isDown) return;
        e.preventDefault();
        const x = e.pageX - track.offsetLeft;
        const walk = (x - startX) * 1.5;
        track.scrollLeft = scrollLeft - walk;
    });
});