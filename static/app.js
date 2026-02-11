const API = {
    agents: () => fetch("/api/agents").then(r => r.json()),
    select: (id) => fetch("/api/select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ agent_id: id }) }).then(r => r.json()),
    chat: (msg) => fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: msg }) }).then(r => r.json()),
    // tools: (name, params) => fetch("/api/tools", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tool_name: name, params: params || {} }) }).then(r => r.json()),
};

const AVATARS = { ceo: "M", chro: "E", regional_manager: "S" };
const COLORS = { ceo: "#6366f1", chro: "#8b5cf6", regional_manager: "#06b6d4" };

let activeAgentId = null;

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

async function init() {
    const data = await API.agents();
    renderAgentList(data.agents);
    const badge = $("#mode-badge");
    badge.textContent = data.mode;
    if (data.mode.includes("live")) badge.classList.add("live");
    $("#btn-reset").addEventListener("click", resetChat);
    $("#btn-send").addEventListener("click", sendMessage);
    $("#input-message").addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
    });
    $("#input-message").addEventListener("input", autoResize);
}

function renderAgentList(agents) {
    const list = $("#agent-list");
    list.innerHTML = "";
    agents.forEach(a => {
        const card = document.createElement("div");
        card.className = "agent-card";
        card.dataset.id = a.id;
        card.innerHTML = `
            <span class="agent-avatar" style="background:${COLORS[a.id]}">${AVATARS[a.id]}</span>
            <div>
                <div class="agent-name">${a.name}</div>
                <div class="agent-title">${a.title}</div>
            </div>`;
        card.addEventListener("click", () => selectAgent(a));
        list.appendChild(card);
    });
}

async function selectAgent(agent) {
    $$(".agent-card").forEach(c => c.classList.remove("active"));
    const card = document.querySelector(`.agent-card[data-id="${agent.id}"]`);
    if (card) card.classList.add("active");

    activeAgentId = agent.id;
    $("#active-avatar").textContent = AVATARS[agent.id];
    $("#active-avatar").style.background = COLORS[agent.id];
    $("#active-name").textContent = agent.name;
    $("#active-title").textContent = agent.title;
    $("#input-message").disabled = false;
    $("#btn-send").disabled = false;
    $("#btn-reset").disabled = false;

    clearMessages();
    showTyping();

    const data = await API.select(agent.id);
    hideTyping();
    addMessage("agent", data.greeting, agent.name);
    updateStatus(data.status);
}

function sendMessage() {
    const input = $("#input-message");
    const msg = input.value.trim();
    if (!msg || !activeAgentId) return;

    input.value = "";
    input.style.height = "auto";
    addMessage("user", msg);
    showTyping();
    setInputEnabled(false);

    API.chat(msg).then(data => {
        hideTyping();
        setInputEnabled(true);
        addMessage("agent", data.response);
        updateStatus(data.status);
    }).catch(err => {
        hideTyping();
        setInputEnabled(true);
        addMessage("agent", "⚠️ The AI Co-Worker Engine is temporarily unavailable. Please wait a moment and try again.");
    });
}

function setInputEnabled(enabled) {
    $("#input-message").disabled = !enabled;
    $("#btn-send").disabled = !enabled;
}

function addMessage(role, text) {
    const container = $("#chat-messages");
    const welcome = container.querySelector(".welcome-screen");
    if (welcome) welcome.remove();

    const div = document.createElement("div");
    div.className = `message ${role}`;

    const avatarLetter = role === "user" ? "U" : (role === "tool" ? "🔧" : (AVATARS[activeAgentId] || "?"));
    const avatarStyle = role === "user" ? "" : (role === "tool" ? "" : `style="background:${COLORS[activeAgentId]}"`);

    div.innerHTML = `
        <div class="msg-avatar" ${avatarStyle}>${avatarLetter}</div>
        <div class="msg-bubble">${role === "tool" ? text : escapeHtml(text)}</div>`;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
}

function showTyping() {
    const container = $("#chat-messages");
    let indicator = container.querySelector(".typing-indicator");
    if (indicator) return;
    indicator = document.createElement("div");
    indicator.className = "typing-indicator";
    indicator.innerHTML = `<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>`;
    container.appendChild(indicator);
    container.scrollTop = container.scrollHeight;
}

function hideTyping() {
    const indicator = $("#chat-messages .typing-indicator");
    if (indicator) indicator.remove();
}

function updateStatus(status) {
    if (!status || !status.persona) return;
    $("#stat-turns").textContent = status.turns;
    $("#stat-rel").textContent = status.relationship_score;
    $("#stat-rel-bar").style.width = status.relationship_score + "%";

    if (status.progress) {
        const covPct = status.progress.coverage_pct;
        $("#stat-cov").textContent = covPct + "%";
        $("#stat-cov-bar").style.width = covPct + "%";
    }
}

function clearMessages() {
    $("#chat-messages").innerHTML = "";
}

function resetChat() {
    if (!activeAgentId) return;
    clearMessages();
    const welcome = document.createElement("div");
    welcome.className = "welcome-screen";
    welcome.innerHTML = `<div class="welcome-icon">🔄</div><h2>Chat Reset</h2><p>Select a co-worker to start a new conversation.</p>`;
    $("#chat-messages").appendChild(welcome);
    activeAgentId = null;
    $$(".agent-card").forEach(c => c.classList.remove("active"));
    $("#active-name").textContent = "Select a Co-Worker";
    $("#active-title").textContent = "Choose from the sidebar to begin";
    $("#input-message").disabled = true;
    $("#btn-send").disabled = true;
}



function autoResize() {
    const ta = $("#input-message");
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 120) + "px";
}

function escapeHtml(str) {
    const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
    return str.replace(/[&<>"']/g, c => map[c]).replace(/\n/g, "<br>");
}

init();
