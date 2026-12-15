// Exit 0 if this Node.js is new enough for the dashboard (Vite 8 needs
// 20.19+ or 22.12+), else 1. Used by `make install`.
const [major, minor] = process.versions.node.split(".").map(Number);
const ok = major > 22 || (major === 22 && minor >= 12) || major === 21 || (major === 20 && minor >= 19);
process.exit(ok ? 0 : 1);
