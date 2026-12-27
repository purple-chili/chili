.tick.schema: {};

.tick.createLog: {[logDir; filename]
  path: logDir + filename;
  // Only the locked writer may repair a torn tail and initialize tick[0].
  if[not null get[`.tick.msgHandle]; .handle.close get[`.tick.msgHandle]];
  .tick.msgHandle: .broker.openLog[path];
  .tick.msgLog: path;
  .tick.logFile: "file://" + path;
  .tick.msgHandle
};

.tick.rollLog: {[logDir; filename]
  path: logDir + filename;
  uri: "file://" + path;
  // Rotate and set tick[0] to the new log's message count in one lpt_lock
  // section: a .tick.upd running between a rotation and a separate counter
  // reset left the replay bound one frame short for the rest of the log.
  // Rolling to the log that is already open changes nothing.
  result: .handle.rotateTick[.tick.msgHandle; uri; 0];
  .tick.msgLog: path;
  .tick.logFile: uri;
  result
};

.tick.upd: {[table; data]
  // lpt[table; data; 0; handle]: log + publish + tick[0; 1] under one lock.
  // lpt[table; data; `seq; handle]: stamp seq = tick[0; 0] + i, then tick[0; count data].
  lpt[table; data; 0; .tick.msgHandle]
};

.tick.subscribe: {[topics]
  topics: $[count topics; topics; key .tick.schema];
  // this.h is the handle for the IPC connection of current stack.
  // Capture log path, application counter and message end with registration.
  bound: .broker.subscribeLog[this.h; topics; .tick.msgHandle];
  (bound[2]; bound[0]; .tick.schema; bound[1])
};

// Register a per-handle row filter for one topic.
.tick.subscribeFiltered: {[topic; column; values]
  bound: .broker.subscribeFilteredLog[this.h; topic; column; values; .tick.msgHandle];
  (bound[2]; bound[0]; .tick.schema; bound[1])
};

.tick.unsubscribe: {[topics]
  topics: $[count topics; topics; key .tick.schema];
  // this is reserved for current stack
  // this.h is the handle for the IPC connection of current stack
  .broker.unsubscribe[this.h; ] each topics;
};

.tick.eod: {[date] .broker.eod[(`eod; date)]; };
