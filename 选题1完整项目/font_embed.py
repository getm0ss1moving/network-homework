"""将允许可编辑嵌入的本机TrueType字体嵌入DOCX，避免中文缺字。"""
import hashlib
import struct
import uuid
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from lxml import etree


def embed_font(path,font_path='/System/Library/Fonts/Supplemental/Arial Unicode.ttf',family='Arial Unicode MS'):
    path=Path(path);font=bytearray(Path(font_path).read_bytes())
    n=struct.unpack('>H',font[4:6])[0];rights=None
    for i in range(n):
        tag,_,offset,_=struct.unpack('>4sIII',font[12+16*i:28+16*i])
        if tag==b'OS/2':rights=struct.unpack('>H',font[offset+8:offset+10])[0]
    if rights is None or rights&2 or (rights&4 and not rights&8):
        raise ValueError('字体不允许可编辑嵌入')
    key=uuid.UUID(bytes=hashlib.sha256(font).digest()[:16]);mask=key.bytes[::-1]
    for i in range(32):font[i]^=mask[i%16]
    with ZipFile(path) as z:parts={name:z.read(name) for name in z.namelist()}
    W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    P='http://schemas.openxmlformats.org/package/2006/relationships'
    table=etree.fromstring(parts['word/fontTable.xml']);ns={'w':W}
    nodes=table.xpath('w:font[@w:name="'+family+'"]',namespaces=ns)
    entry=nodes[0] if nodes else etree.SubElement(table,'{'+W+'}font',{'{'+W+'}name':family})
    for child in list(entry):
        if child.tag.endswith('embedRegular'):entry.remove(child)
    etree.SubElement(entry,'{'+W+'}embedRegular',{'{'+R+'}id':'rIdCourseFont','{'+W+'}fontKey':'{'+str(key).upper()+'}'})
    relname='word/_rels/fontTable.xml.rels'
    rels=etree.fromstring(parts[relname]) if relname in parts else etree.Element('{'+P+'}Relationships',nsmap={None:P})
    for child in list(rels):
        if child.get('Id')=='rIdCourseFont':rels.remove(child)
    etree.SubElement(rels,'{'+P+'}Relationship',Id='rIdCourseFont',Type=R+'/font',Target='fonts/course-font.odttf')
    parts[relname]=etree.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
    parts['word/fontTable.xml']=etree.tostring(table,xml_declaration=True,encoding='UTF-8',standalone=True)
    parts['word/fonts/course-font.odttf']=bytes(font)
    types=etree.fromstring(parts['[Content_Types].xml']);C='http://schemas.openxmlformats.org/package/2006/content-types'
    if not any(x.get('Extension')=='odttf' for x in types):
        etree.SubElement(types,'{'+C+'}Default',Extension='odttf',ContentType='application/vnd.openxmlformats-officedocument.obfuscatedFont')
    parts['[Content_Types].xml']=etree.tostring(types,xml_declaration=True,encoding='UTF-8',standalone=True)
    settings=etree.fromstring(parts['word/settings.xml'])
    if settings.find('{'+W+'}embedTrueTypeFonts') is None:etree.SubElement(settings,'{'+W+'}embedTrueTypeFonts')
    parts['word/settings.xml']=etree.tostring(settings,xml_declaration=True,encoding='UTF-8',standalone=True)
    with ZipFile(path,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,body in parts.items():z.writestr(name,body)

if __name__=='__main__':
    import sys
    for path in sys.argv[1:]:embed_font(path)
