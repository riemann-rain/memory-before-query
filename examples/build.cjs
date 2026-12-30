// Bundle the exact tested learner and simulator into a standalone HTML file.
const fs=require("node:fs");
const path=require("node:path");
const root=path.resolve(__dirname,"..");
const read=name=>fs.readFileSync(path.join(root,name),"utf8").replace(/\r\n?/g,"\n");
const src=["active_memory/learner.js","examples/world.js","active_memory/demo.js"];
const body=src.map(file=>"<script>\n"+read(file)+"</script>").join("\n");
const html=read("active_memory/template.html").replace("<!-- MEMORY_SCRIPTS -->",()=>body);
fs.mkdirSync(path.join(root,"docs"),{recursive:true});
fs.writeFileSync(path.join(root,"docs","lab.html"),html);
