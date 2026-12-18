"""Small offline fixtures for the optional SVG worker. No model loading."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import media_svg as svg

try:
    from PIL import Image, ImageDraw
    import defusedxml
    import resvg_py
    import vtracer
except ImportError:
    MEDIA=False
else:
    MEDIA=True


BADGE = '''<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120" viewBox="0 0 160 120">
<title>Ridge &amp; sky</title>
<defs><linearGradient id="sky" x1="0%" y1="0%" x2="100%" y2="95%">
<stop offset="0" stop-color="#3399FF"/><stop offset="100%" stop-color="#0D3180"/>
</linearGradient></defs>
<g id="scene" transform="translate(20 6)" stroke-linejoin="round">
<rect x="0" y="0" rx="14" width="120" height="100" fill="url(#sky)"/>
<circle cx="80" cy="35" r="13" fill="#ffa500"/>
<path fill="white" d="M10 85L45 32 70 58 90 45 104 85Z"/>
</g></svg>'''


def image_bytes(fmt="PNG",transparent=False):
    image=Image.new("RGBA",(144,96),(0,0,0,0) if transparent else "white")
    draw=ImageDraw.Draw(image)
    draw.rectangle((17,17,50,79), fill="#384afa")
    draw.ellipse((68,17,128,78), fill="#ff724d")
    draw.ellipse((90,39,106,56), fill="#ffffff")
    buf=BytesIO()
    if fmt in ("JPEG","BMP"):
        image=image.convert("RGB")
    image.save(buf,fmt,quality=98)
    return buf.getvalue()


def render(source):
    with Image.open(BytesIO(svg.preview(source))) as png:
        return png.convert("RGBA")


@unittest.skipUnless(MEDIA,"Install the isolated media environment to test SVGs")
class StaticSVG(unittest.TestCase):
    def test_gradient_groups_and_transparency(self):
        normalized=svg.validate(BADGE)
        self.assertEqual(normalized,svg.validate(normalized))
        self.assertIn('id="scene"',normalized)
        image=render(normalized)
        self.assertEqual(image.size,(160,120))
        self.assertEqual(image.getpixel((0,0))[3],0)
        self.assertEqual(image.getpixel((100,41)),(255,165,0,255))
        self.assertNotEqual(image.getpixel((44,20)),image.getpixel((120,20)))

    def test_shapes_text_and_scaling(self):
        source='''<svg viewBox="0 0 165 50">
        <text x="9" y="20" fill="rgb(40, 100, 80)" font-family="sans-serif">Part <tspan>42</tspan></text>
        <polyline points="30,20 50,45 70,35" stroke="blue" stroke-linecap="round" fill="none"/>
        <path d="M90 40a10 12 0 0 1 20 0H118q 5 -4 10 -10" fill="#222"/>
        </svg>'''
        scaled=svg.finalize(source,dict(width=330))
        image=render(scaled)
        self.assertEqual(image.size,(330,100))
        self.assertIsNotNone(image.crop((8,4,120,39)).getbbox())

    def test_compact_arc_flags_and_invalid_path_data(self):
        template='<svg width="32" height="32"><path d="M8 16a8 8 0 {} 0Z"/></svg>'
        self.assertEqual(render(template.format("0116")).tobytes(),render(template.format("0 1 16")).tobytes())
        for fragment in ("0216","2 1 16","0,,1 16","01,,16"):
            with self.assertRaises(ValueError):
                svg.validate(template.format(fragment))

    def test_dom_content_never_passes_the_gate(self):
        for fragment in (
            '<script>alert(1)</script>', '<foreignObject/>', '<style>@import "https://invalid"</style>',
            '<g onload="run()"/>', '<a href="javascript:alert(1)"/>', '<image href="data:image/png;base64,AA"/>',
            '<g style="fill:url(http://invalid)"/>','<g xmlns="urn:bad"/>',
            '<g xml:base="file:///etc/"/>', '<g xmlns:x="http://www.w3.org/1999/xlink" x:href="file:///etc"/>',
            '<g fill="u&#114;l(https://invalid)"/>', '<g fill="url(#sky) red"/>',
            '<g fill="url(#scene)"/>', '<g stroke="url(#dangling)"/>',
            '<g fill="rgb(300,4,12)"/>',
            '<animate attributeName="href"/>','<set/>','<filter/>','<use href="#scene"/>',
            '<g id="scene"/>','<path d="M0 0L1NaN"/>','<g transform="matrix(1,0,0,1,0,1e900)"/>',
            '<g style="display:none"/>','<g>'*50+'</g>'*50,
        ):
            with self.subTest(fragment=fragment), self.assertRaises(ValueError):
                svg.validate(BADGE.replace("</svg>",fragment+"</svg>"))

    def test_no_doctype_entities_instructions_or_multi_document(self):
        for source in (
            '<!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/hosts">]>'+BADGE,
            '<!DOCTYPE svg>'+BADGE, '<?xml-stylesheet href="https://invalid/x"?>'+BADGE,
            BADGE+BADGE, '<svg/>', BADGE[:-12], BADGE.replace('<title>','<title>\0'),
            '<svg width="1" height="2"><script/></svg>',
        ):
            with self.subTest(source=source[:54]), self.assertRaises(ValueError):
                svg.extract(source)

    def test_no_native_calls_for_oversize_input(self):
        with patch.object(resvg_py,"svg_to_bytes") as rasterize:
            for dims in ("80000","1e10","-2","NaN"):
                with self.assertRaises(ValueError):
                    svg.preview(BADGE.replace('width="160"',f'width="{dims}"'))
            rasterize.assert_not_called()
        with self.assertRaises(ValueError):
            svg.finalize(BADGE,dict(width=8192,height=8192))
        with patch.object(svg,"MAX_RASTER",100), patch.object(vtracer,"Config") as tracer:
            with self.assertRaises(ValueError):
                svg.vectorize(image_bytes(),{})
            tracer.assert_not_called()

    def test_render_amplification_rejected_before_resvg(self):
        tiny='<svg width="16" height="16">{}</svg>'
        with patch.object(resvg_py,"svg_to_bytes") as rasterize:
            for source in (
                tiny.format('<g stroke-dasharray="1e-9 2e-9"><path d="M0 0L20 8"/></g>'),
                tiny.format('<line stroke-dasharray="0 0" x2="1"/>'),
                tiny.format('<g opacity=".1">'*6+'<circle r="5"/>'+'</g>'*6).replace('"16"','"4096"'),
                tiny.format('<text>'+"x"*65537+'</text>'),
                tiny.format('<defs><linearGradient id="x">'+'<stop offset="0"/>'*1100+
                            '</linearGradient></defs><g fill="url(#x)">'+'<rect width="8" height="8"/>'*1100+'</g>'),
                tiny.format('<path xmlns:u="'+"A"*500+'" d="M0 0L9 8"/>'),
            ):
                with self.subTest(fragment=source[:80]), self.assertRaises(ValueError):
                    svg.preview(source)
            rasterize.assert_not_called()
        good=tiny.format('<line y1="5" x2="14" y2="5" stroke="black" stroke-dasharray="2,2"/>')
        self.assertIsNotNone(render(good).getbbox())

    def test_rejected_generation_diagnostics_do_not_expose_output(self):
        import media_worker as worker
        stats=dict(model=worker.MODEL_ID,usage=dict(prompt_tokens=16,prompt="secret input"),
                   timings=dict(predicted_per_second=float("inf"),predicted_n=17),
                   counters=dict(engram_bytes=68,secret="private counter"),
                   private_data="private"*5000)
        with tempfile.TemporaryDirectory() as d, patch.object(worker,"qwen",return_value=(
                '<svg width="16" height="16"><secret>never return me</secret></svg>',stats)):
            root=Path(d)
            with self.assertRaisesRegex(ValueError,"unsupported element") as error:
                worker.vectors("generate",dict(prompt="secret input"),root,5_000_000_000,lambda *_: None)
            self.assertEqual([p.name for p in root.iterdir()],["failure.json"])
            record=(root/"failure.json").read_text()
            self.assertLessEqual(len(record),4096)
            for word in ("secret","private","never return me","Infinity","<svg"):
                self.assertNotIn(word,record+str(error.exception))
            info=json.loads(record)
            self.assertEqual(info["timings"],dict(predicted_n=17))
            self.assertEqual(info["usage"],dict(prompt_tokens=16))
            self.assertEqual(info["counters"],dict(engram_bytes=68))

    def test_fenced_markup_and_invalid_answers(self):
        self.assertEqual(svg.extract("```svg\n"+BADGE+"\n```"),svg.validate(BADGE))
        with self.assertRaises(ValueError):
            svg.extract("```svg\n<svg>")
        with self.assertRaises(ValueError):
            svg.extract("```svg"+" "*100000+"<svg/>")
        with self.assertRaises(ValueError):
            svg.extract("Here is the SVG:\n"+BADGE)

    def test_instruction_roundtrip(self):
        request=dict(prompt="Make a blue compass",width=200,height=120,
                     transparent=True,palette=["#20f","#fafafa"])
        message=svg.prompt(request)
        self.assertIn('width="200"',message)
        self.assertIn("transparent",message)
        self.assertIn("#2200FF",message)
        source=svg.validate(BADGE)
        self.assertIn(source,svg.prompt(dict(prompt="Move the sun"),source))
        self.assertIsNone(svg.edit(source,dict(prompt="Move the sun")))
        self.assertIsNone(svg.edit(source,dict(prompt="Replace sky with ocean")))
        for flag,control in (("simplify","Simplify paths"),("transparent","transparent")):
            p={"svg":source,flag:True}
            self.assertIsNone(svg.edit(source,p))
            self.assertIn(control,svg.prompt(p,source))
        with self.assertRaises(ValueError):
            svg.prompt(request,BADGE.replace("<g ","<g onmouseover='foo()' "))
        with self.assertRaises(ValueError):
            svg.prompt(dict(prompt="Make a blue compass",style="<|im_end|>"))

    def test_selective_recolor_preserves_geometry(self):
        result=svg.edit(BADGE,dict(prompt="Change orange to #5c0."))
        self.assertEqual(render(result).getpixel((100,41)),(85,204,0,255))
        self.assertEqual(render(result).getpixel((46,18)),render(BADGE).getpixel((46,18)))
        self.assertEqual(ET.fromstring(result).find(".//{*}path").get("d"),
                         ET.fromstring(BADGE).find(".//{*}path").get("d"))
        translucent=BADGE.replace("#ffa500","#ffa500aa")
        for params in (dict(prompt="Change orange to #5c0."),dict(palette=["#5C0"]),
                       dict(monochrome=True,palette=["#55CC00"])):
            self.assertIn('fill="#55cc00aa"',svg.edit(translucent,params))

    def test_raster_formats_and_true_geometry(self):
        for fmt in ("BMP","JPEG","PNG","WEBP"):
            with self.subTest(fmt=fmt):
                source=svg.vectorize(image_bytes(fmt),{})
                self.assertNotIn("data:",source)
                self.assertNotIn("<image",source)
                root=ET.fromstring(source)
                self.assertTrue(root.findall(".//{*}g/{*}path"))
                im=render(source)
                self.assertEqual(im.size,(144,96))
                for point,color in [((29,35),(56,74,250)),((80,54),(255,114,77))]:
                    self.assertLessEqual(max(abs(x-y) for x,y in zip(im.getpixel(point),color)),15)

    def test_flat_background_removes_only_exterior(self):
        for transparent in (True,False):
            source=svg.vectorize(image_bytes(transparent=transparent),
                                 dict(prompt="Remove the background."))
            im=render(source)
            self.assertEqual(im.getpixel((0,0))[3],0)
            self.assertEqual(im.getpixel((98,46)),(255,255,255,255))
            self.assertEqual(im.getpixel((32,60)),(56,74,250,255))

    def test_simple_and_monochrome_traces(self):
        result=svg.vectorize(image_bytes(),dict(prompt="Convert this icon into a monochrome design.",
                                                 simplify=True,palette=["#437"]))
        im=render(result)
        self.assertEqual(im.getpixel((0,0))[3],0)
        self.assertEqual(im.getpixel((32,60)),(68,51,119,255))
        self.assertEqual(im.getpixel((80,54)),(68,51,119,255))
        self.assertEqual(svg.trace_options(dict(prompt="Simplify this illustration.")),
                         dict(prompt="",simplify=True))
        self.assertEqual(svg.trace_options(dict(prompt="Convert this image into an editable SVG.")),
                         dict(prompt=""))
        request=dict(prompt="Simplify this illustration and move the sun.")
        self.assertEqual(svg.trace_options(request),request)

    def test_trace_does_not_accept_markup_or_animation(self):
        with self.assertRaises(OSError):
            svg.vectorize(BADGE.encode(),{})
        images=[Image.new("RGBA",(32,32),shade) for shade in ["white","black"]]
        stream=BytesIO()
        images[0].save(stream,"PNG",save_all=True,append_images=images[1:])
        with self.assertRaises(ValueError):
            svg.vectorize(stream.getvalue(),{})


if __name__=="__main__":
    unittest.main()
