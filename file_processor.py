import logging
from typing import Optional

logger = logging.getLogger(__name__)

def process_file(uploaded_file) -> Optional[str]:
    try:
        file_name = uploaded_file.name
        logger.info(f"处理文件: {file_name}")
        
        if file_name.endswith('.txt'):
            return _process_txt(uploaded_file)
        elif file_name.endswith('.pdf'):
            return _process_pdf(uploaded_file)
        elif file_name.endswith('.docx'):
            return _process_docx(uploaded_file)
        else:
            logger.error(f"不支持的文件类型: {file_name}")
            return None
    
    except Exception as e:
        logger.error(f"文件处理失败: {e}", exc_info=True)
        return None

def _process_txt(file) -> Optional[str]:
    try:
        content = file.read().decode('utf-8')
        logger.info(f"TXT 文件处理成功: {len(content)} 字符")
        return content
    except Exception as e:
        logger.error(f"TXT 处理失败: {e}")
        return None

def _process_pdf(file) -> Optional[str]:
    try:
        import PyPDF2
        
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            text += page.extract_text()
        
        logger.info(f"PDF 处理成功: {len(text)} 字符")
        return text
    
    except ImportError:
        logger.error("需要安装 PyPDF2: pip install PyPDF2")
        return None
    except Exception as e:
        logger.error(f"PDF 处理失败: {e}")
        return None

def _process_docx(file) -> Optional[str]:
    try:
        from docx import Document
        
        doc = Document(file)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        
        logger.info(f"DOCX 处理成功: {len(text)} 字符")
        return text
    
    except ImportError:
        logger.error("需要安装 python-docx: pip install python-docx")
        return None
    except Exception as e:
        logger.error(f"DOCX 处理失败: {e}")
        return None
