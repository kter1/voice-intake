// Exit 0 if this Node.js can run the dashboard (Vite 8 supports 20.19+ within
// 20.x, and 22.12 or newer; not 21), else 1. Used by `make install`.
const [major, minor] = process.versions.node.split(".").map(Number);
const ok = major > 22 || (major === 22 && minor >= 12) || (major === 20 && minor >= 19);
process.exit(ok ? 0 : 1);
