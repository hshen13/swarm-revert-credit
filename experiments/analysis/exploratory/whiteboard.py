"""QA inference with an injected batched generator. No answer labels or support IDs in its API."""
import re
from credit import Card, Trace, normalize, reader_triggers
from split_audit import label_blind_indices

SYSTEM="Solve the task by following the instructions for your assigned role."
READER=("Report one fact from your share that is needed to answer the question given the board. "
        "VALUE is the new entity as it appears in the evidence. Write only one line: VALUE: <span>\n"
        "If you have nothing new to add, write only NONE.")
TRIGGER=("Your evidence mentions the board value(s): {values}. Report the fact your evidence gives about them "
         "that is needed to answer the question. Do not repeat a board value. VALUE is the new entity as it "
         "appears in the evidence. Write only one line: VALUE: <span>\n"
         "If you have nothing new to add, write only NONE.")
ANSWER=("Use the board to answer the question. Write only ANSWER: <shortest answer span> "
        "if the board has enough information, or MORE if you need more information.")
FINAL="Use the board to answer the question. Write only ANSWER: <shortest answer span>."

def prefix(question,board):
    rows=''.join(f'\n\n- {c.title} → {c.value}: "{c.sentence}"' for c in board)
    return "Problem:\n"+question+"\n\n\nBoard:"+rows

def validate(text,wave,reader,evidence,triggers,board,new):
    match=re.fullmatch(r"VALUE:[ \t]*([^|\r\n]+)",text.strip())
    if not match:
        return None
    value=match[1].strip()
    normal=normalize(value)
    if not normal or any(normal==normalize(c.value) for c in board):
        return None
    for paragraph in evidence:
        title,_,body=paragraph.partition("\n")
        for sentence in re.split(r"(?<=[.!?])\s+",body.strip()):
            if normal not in normalize(sentence):
                continue
            if normalize(title)==normal or any(normalize(c.value)==normal and
                    (c.reader==reader or normalize(c.title)==normalize(title)) for c in new):
                return None
            return Card(wave,reader,value,triggers,title,sentence)
    return None

def parsed(text):
    text=text.strip()
    if not re.fullmatch(r"ANSWER:[ \t]*\S[^\r\n]*",text,re.I):
        return None
    text=text.rsplit("</think>",1)[-1]
    text=re.sub(r"<\|channel>thought.*?<channel\|>","",text,flags=re.S)
    match=re.fullmatch(r"ANSWER:[ \t]*(.+)",text,re.I)
    return (match[1].strip().strip("*").strip() or None) if match else None

def run(key,question,evidence,generate,*,width=16,max_waves=4):
    """Label-independent default. Each passage is 'title' + newline + 'body'."""
    indices=label_blind_indices(key,len(evidence),width)
    return run_assigned(question,tuple(tuple(evidence[i] for i in h) for h in indices),
                        generate,max_waves=max_waves)

def run_assigned(question,shares,generate,*,max_waves=4):
    """Replay preassigned evidence. Callback takes (wave, system, [(role,text,cap), ...]).
    Role is the reader index or the string 'answerer'. Return one string per request.
    """
    if not shares or max_waves<1:
        raise ValueError("Need at least one reader and one wave")
    board,posts,answers=(),[],0
    for wave in range(1,max_waves+2):
        values={i:reader_triggers(board,wave,i,h) for i,h in enumerate(shares)}
        active=[i for i in values if wave==1 or values[i]]
        final=wave>max_waves or not active
        start=prefix(question,board)
        if final or wave>=3:
            answers+=1
            [text]=generate(wave,SYSTEM,[("answerer",start+"\n\n"+(FINAL if final else ANSWER),16)])
            if final or text.strip()!="MORE":
                return Trace(question,board,tuple(posts),parsed(text),wave,answers)
        batch=[]
        for i in active:
            instruction=TRIGGER.format(values="; ".join(values[i])) if values[i] else READER
            text=start+"\n\nYour evidence:\n"+"\n\n".join(shares[i])+"\n\n"+instruction
            batch.append((i,text,32))
        new=[]
        for i,text in zip(active,generate(wave,SYSTEM,batch),strict=True):
            card=validate(text,wave,i,shares[i],values[i],board,new)
            posts.append(None if card is None else len(board)+len(new))
            if card is not None:
                new.append(card)
        board+=tuple(new)
    raise AssertionError("Missing final answer call")
