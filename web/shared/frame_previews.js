export function addFramePreviews(panel) {
    const container = document.createElement("div");
    container.style.cssText = "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));grid-template-rows:minmax(0,1fr);gap:8px;flex:1 1 0;min-height:0;overflow:hidden";
    const images = Array.from({length: 2}, (_, index) => {
        const image = document.createElement("img");
        image.alt = "";
        image.style.cssText = "display:block;width:100%;height:100%;min-width:0;min-height:0;object-fit:contain";
        image.style.gridColumn = String(index + 1);
        image.style.gridRow = "1";
        return image;
    });
    const revisions = [0, 0];
    return urls => images.forEach((image, index) => {
        if (urls?.length && urls[index] === undefined) return;
        const url = urls?.[index];
        if (url && image.getAttribute("src") === url && image.isConnected) return;
        const revision = ++revisions[index];
        image.remove();
        if (!container.childElementCount) container.remove();
        image.onload = image.onerror = null;
        if (!url) { image.removeAttribute("src"); return; }
        image.onload = () => {
            if (revision !== revisions[index]) return;
            const following = index === 0 && images[1].parentElement === container ? images[1] : null;
            container.insertBefore(image, following);
            if (!container.parentElement) panel.append(container);
        };
        image.onerror = () => { if (revision === revisions[index]) image.remove(); };
        image.src = url;
    });
}
