"""Genera el PDF del reporte formal a partir de reporte_sprint3.html con Chrome (Playwright).

Paso 1: arma el índice general, el de figuras y el de tablas a partir de los títulos del documento.
Paso 2: genera un PDF de prueba con marcas invisibles y localiza la página de cada título.
Paso 3: escribe los números de página en los índices y genera el PDF final.
Uso (desde la raíz del repositorio): python reports/generar_pdf.py [ruta_a_chrome]
Requiere: pip install playwright pypdf && playwright install chromium
"""
import asyncio, sys, io, re
from pathlib import Path
from playwright.async_api import async_playwright
from pypdf import PdfReader

AQUI = Path(__file__).resolve().parent
SALIDA = AQUI / '26B_AVI_d04_sp3_eq4_Venegas_Garcia_Eduardo_Yoab.pdf'
PIE = ('<div style="width:100%;font-family:Arial,\'Liberation Sans\',sans-serif;font-size:10pt;color:#000;'
       'padding:0 2.5cm;text-align:right"><span class="pageNumber"></span></div>')

ARMAR = r"""
() => {
  const items = [];
  const fila = (cls, txt) => `<div class="${cls}"><span class="tx">${txt}</span><span class="dots"></span><span class="pg">00</span></div>`;
  let h = '', f = '', t = '';
  document.querySelectorAll('[data-toc], .fn, .tn').forEach(el => {
    const i = items.length; items.push(i);
    const m = document.createElement('span'); m.className = 'marker'; m.textContent = `QZ${i}QZ`; el.prepend(m);
    if (el.matches('[data-toc]')) {
      const txt = el.textContent.replace(`QZ${i}QZ`, '').trim();
      h += fila(el.dataset.toc === '1' ? 'n1' : 'n2', txt).replace('class="pg"', `class="pg" data-i="${i}"`);
    } else {
      const tit = el.nextElementSibling.innerHTML;
      const num = el.textContent.replace(`QZ${i}QZ`, '').trim();
      const linea = fila(el.classList.contains('fn') ? 'fig' : 'tab', `<i>${num}.</i> ${tit}`).replace('class="pg"', `class="pg" data-i="${i}"`);
      if (el.classList.contains('fn')) f += linea; else t += linea;
    }
  });
  document.getElementById('tocH').innerHTML = h;
  document.getElementById('tocF').innerHTML = f;
  document.getElementById('tocT').innerHTML = t;
  return items.length;
}
"""

async def main():
    async with async_playwright() as p:
        kw = {'executable_path': sys.argv[1]} if len(sys.argv) > 1 else {}
        b = await p.chromium.launch(**kw); pg = await b.new_page()
        await pg.goto((AQUI / 'reporte_sprint3.html').as_uri(), wait_until='networkidle')
        n = await pg.evaluate(ARMAR)
        opts = dict(format='Letter', print_background=True, prefer_css_page_size=True, display_header_footer=True,
                    header_template='<span></span>', footer_template=PIE)
        prueba = await pg.pdf(**opts)
        paginas = {}
        for k, page in enumerate(PdfReader(io.BytesIO(prueba)).pages, start=1):
            for i in re.findall(r'QZ(\d+)QZ', page.extract_text() or ''):
                paginas.setdefault(int(i), k)
        faltan = [i for i in range(n) if i not in paginas]
        assert not faltan, f'no se encontró la página de los elementos {faltan}'
        await pg.evaluate("p => { document.querySelectorAll('.pg[data-i]').forEach(e => e.textContent = p[e.dataset.i]); document.querySelectorAll('.marker').forEach(m => m.remove()); }",
                          {str(k): v for k, v in paginas.items()})
        final = await pg.pdf(**opts)
        await b.close()
    from pypdf import PdfWriter
    w = PdfWriter(clone_from=PdfReader(io.BytesIO(final)))
    w.add_metadata({'/Title': 'Sprint 3. Análisis histórico y modelo predictivo de la calidad del aire en Tlaquepaque (2015-2024)',
                    '/Author': 'Alcantar López, J. E.; Acosta Arreola, A. Y.; Venegas García, E. Y.',
                    '/Subject': 'Análisis y Visualización de la Información 26B · CUCEI, Universidad de Guadalajara'})
    with open(SALIDA, 'wb') as fh: w.write(fh)
    r = PdfReader(SALIDA)
    print('PDF:', SALIDA.name, '·', len(r.pages), 'páginas ·', n, 'entradas de índice')

asyncio.run(main())
