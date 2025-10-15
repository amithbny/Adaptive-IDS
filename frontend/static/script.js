class IDSDashboard {
    constructor() {
        this.initializeElements();
        this.initializeState();
        this.initializeChart();
        this.bindEvents();
        this.checkInitialStatus();
        this.initializeSystemStatus(); // Initialize status on load
    }

    initializeElements() {
        // Buttons
        this.startBtn = document.getElementById('start-btn');
        this.stopBtn = document.getElementById('stop-btn');
        this.downloadBtn = document.getElementById('download-btn');
        
        // KPI Elements
        this.totalEventsEl = document.getElementById('total-events');
        this.attacksDetectedEl = document.getElementById('attacks-detected');
        this.activeBlocksEl = document.getElementById('active-blocks');
        this.attackerIpsEl = document.getElementById('attacker-ips');
        this.logTableBodyEl = document.getElementById('log-table-body');
        
        // Chart Context
        this.eventChartCtx = document.getElementById('event-chart').getContext('2d');
        
        // Status Elements
        this.engineStatusEl = document.getElementById('engine-status');
        this.modelStatusEl = document.getElementById('model-status');
        this.ns3StatusEl = document.getElementById('ns3-status');
    }

    initializeState() {
        this.state = {
            totalEvents: 0,
            attacksDetected: 0,
            normalCount: 0,
            blockedIPs: new Set(),
            attackerIps: new Set(),
            eventSource: null,
            isRunning: false,
            modelLoaded: false,
            ns3Connected: false,
            lastHeartbeat: null
        };
    }

    initializeSystemStatus() {
        // Set initial status
        this.updateSystemStatus('engine', 'stopped', 'IDS Engine is ready');
        this.updateSystemStatus('model', 'not-loaded', 'Model not loaded');
        this.updateSystemStatus('ns3', 'disconnected', 'NS-3 not connected');
        
        // Start heartbeat monitor
        this.startHeartbeatMonitor();
    }

    startHeartbeatMonitor() {
        // Check system status every 5 seconds
        setInterval(() => {
            this.checkSystemHealth();
        }, 5000);
    }

    checkSystemHealth() {
        // Check if system is running but no events for a while
        if (this.state.isRunning && this.state.lastHeartbeat) {
            const timeSinceLastHeartbeat = Date.now() - this.state.lastHeartbeat;
            if (timeSinceLastHeartbeat > 30000) { // 30 seconds without data
                this.updateSystemStatus('ns3', 'warning', 'NS-3 connection unstable');
            }
        }
    }

    updateSystemStatus(component, status, message = '') {
        const statusMap = {
            'engine': {
                element: this.engineStatusEl,
                states: {
                    'stopped': { class: 'status--alert', text: 'Stopped' },
                    'starting': { class: 'status--warning', text: 'Starting...' },
                    'running': { class: 'status--normal pulse', text: 'Running' },
                    'error': { class: 'status--block', text: 'Error' }
                }
            },
            'model': {
                element: this.modelStatusEl,
                states: {
                    'not-loaded': { class: 'status--alert', text: 'Not Loaded' },
                    'loading': { class: 'status--warning', text: 'Loading...' },
                    'loaded': { class: 'status--normal', text: 'Loaded' },
                    'error': { class: 'status--block', text: 'Error' }
                }
            },
            'ns3': {
                element: this.ns3StatusEl,
                states: {
                    'disconnected': { class: 'status--alert', text: 'Disconnected' },
                    'connecting': { class: 'status--warning', text: 'Connecting...' },
                    'connected': { class: 'status--normal', text: 'Connected' },
                    'warning': { class: 'status--warning pulse', text: 'Unstable' },
                    'error': { class: 'status--block', text: 'Error' }
                }
            }
        };

        const componentConfig = statusMap[component];
        if (componentConfig && componentConfig.states[status]) {
            const state = componentConfig.states[status];
            componentConfig.element.textContent = state.text;
            componentConfig.element.className = `status-badge ${state.class}`;
            
            // Update state tracking
            if (component === 'engine') {
                this.state.isRunning = status === 'running';
            } else if (component === 'model') {
                this.state.modelLoaded = status === 'loaded';
            } else if (component === 'ns3') {
                this.state.ns3Connected = status === 'connected';
            }

            // Log status changes (optional)
            if (message) {
                console.log(`🔄 ${component.toUpperCase()} Status: ${state.text} - ${message}`);
            }
        }
    }

    initializeChart() {
        this.eventChart = new Chart(this.eventChartCtx, {
            type: 'doughnut',
            data: {
                labels: ['Normal Traffic', 'Threats Detected', 'Blocked'],
                datasets: [{
                    data: [0, 0, 0],
                    backgroundColor: [
                        'rgba(74, 222, 128, 0.8)',
                        'rgba(255, 183, 77, 0.8)',
                        'rgba(255, 77, 109, 0.8)'
                    ],
                    borderColor: [
                        'rgba(74, 222, 128, 1)',
                        'rgba(255, 183, 77, 1)',
                        'rgba(255, 77, 109, 1)'
                    ],
                    borderWidth: 2,
                    borderAlign: 'inner'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '70%',
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            color: '#a0aec0',
                            font: { size: 11 },
                            padding: 15
                        }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(30, 42, 74, 0.9)',
                        titleColor: '#ffffff',
                        bodyColor: '#a0aec0',
                        callbacks: {
                            label: function(context) {
                                const label = context.label || '';
                                const value = context.raw || 0;
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = total > 0 ? Math.round((value / total) * 100) : 0;
                                return `${label}: ${value} (${percentage}%)`;
                            }
                        }
                    }
                }
            }
        });
    }

    bindEvents() {
        this.startBtn.addEventListener('click', () => this.startIDS());
        this.stopBtn.addEventListener('click', () => this.stopIDS());
        this.downloadBtn.addEventListener('click', () => this.downloadReport());
    }

    async startIDS() {
        this.resetState();
        this.updateUIState('starting');
        
        // Update status indicators
        this.updateSystemStatus('engine', 'starting', 'Initializing IDS engine...');
        this.updateSystemStatus('model', 'loading', 'Loading detection model...');
        this.updateSystemStatus('ns3', 'connecting', 'Establishing NS-3 connection...');
        
        try {
            await this.makeRequest('/start', 'POST');
            
            // Model loaded successfully
            this.updateSystemStatus('model', 'loaded', 'Model loaded successfully');
            
            this.startEventStream();
        } catch (error) {
            console.error('Failed to start IDS:', error);
            this.updateSystemStatus('engine', 'error', `Failed to start: ${error.message}`);
            this.updateSystemStatus('model', 'error', 'Failed to load model');
            this.updateUIState('stopped');
        }
    }

    async stopIDS() {
        this.updateSystemStatus('engine', 'starting', 'Shutting down IDS...');
        this.updateSystemStatus('ns3', 'connecting', 'Closing NS-3 connection...');
        
        try {
            await this.makeRequest('/stop', 'POST');
            this.stopEventStream();
            this.updateUIState('stopped');
            
            // Update status after successful stop
            this.updateSystemStatus('engine', 'stopped', 'IDS stopped successfully');
            this.updateSystemStatus('ns3', 'disconnected', 'NS-3 connection closed');
        } catch (error) {
            console.error('Failed to stop IDS:', error);
            this.updateSystemStatus('engine', 'error', `Failed to stop: ${error.message}`);
        }
    }

    downloadReport() {
        window.location.href = '/download-report';
    }

    async makeRequest(url, method) {
        const response = await fetch(url, { method });
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        return response;
    }

    startEventStream() {
        this.updateSystemStatus('ns3', 'connecting', 'Waiting for NS-3 data stream...');
        
        this.state.eventSource = new EventSource('/stream-logs');
        
        this.state.eventSource.onopen = () => {
            console.log('✅ EventSource connection opened');
            this.updateSystemStatus('ns3', 'connected', 'Receiving real-time data');
            this.updateSystemStatus('engine', 'running', 'Monitoring network traffic');
        };

        this.state.eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                this.state.lastHeartbeat = Date.now(); // Update heartbeat
                
                if (data.type === 'system') {
                    // Handle system messages
                    this.handleSystemMessage(data);
                } else {
                    // Handle event data
                    this.processEventData(data);
                }
            } catch (error) {
                console.error('Failed to parse event data:', error);
            }
        };

        this.state.eventSource.onerror = (error) => {
            console.error('EventSource error:', error);
            this.updateSystemStatus('ns3', 'error', 'Connection lost');
            this.stopEventStream();
            this.updateUIState('stopped');
        };
    }

    handleSystemMessage(data) {
        // Handle different types of system messages
        switch (data.message) {
            case 'MODEL_LOADED':
                this.updateSystemStatus('model', 'loaded', 'Detection model ready');
                break;
            case 'NS3_CONNECTED':
                this.updateSystemStatus('ns3', 'connected', 'NS-3 simulation connected');
                break;
            case 'NS3_DISCONNECTED':
                this.updateSystemStatus('ns3', 'disconnected', 'NS-3 simulation ended');
                break;
            case 'HEARTBEAT':
                this.state.lastHeartbeat = Date.now();
                break;
            default:
                console.log('🔧 System message:', data.message);
        }
    }

    stopEventStream() {
        if (this.state.eventSource) {
            this.state.eventSource.close();
            this.state.eventSource = null;
        }
    }

    processEventData(data) {
        this.updateState(data);
        this.updateKPIs();
        this.updateChart();
        this.updateIPsList();
        this.addLogEntry(data);
    }

    updateState(data) {
        this.state.totalEvents++;
        
        if (data.action === 'ALERT' || data.action === 'BLOCK') {
            this.state.attacksDetected++;
        } else {
            this.state.normalCount++;
        }

        if (data.action === 'BLOCK') {
            this.state.blockedIPs.add(data.ip);
        }

        if (data.action === 'ALERT' || data.action === 'BLOCK') {
            this.state.attackerIps.add(data.ip);
        }
    }

    updateKPIs() {
        this.totalEventsEl.textContent = this.state.totalEvents.toLocaleString();
        this.attacksDetectedEl.textContent = this.state.attacksDetected.toLocaleString();
        this.activeBlocksEl.textContent = this.state.blockedIPs.size;
    }

    updateChart() {
        this.eventChart.data.datasets[0].data = [
            this.state.normalCount,
            this.state.attacksDetected,
            this.state.blockedIPs.size
        ];
        this.eventChart.update('active');
    }

    updateIPsList() {
        const emptyState = this.attackerIpsEl.querySelector('.empty-state');
        if (emptyState) emptyState.remove();

        this.attackerIpsEl.innerHTML = '';
        this.state.attackerIps.forEach(ip => {
            const li = document.createElement('li');
            li.innerHTML = `
                <div class="ip-address">
                    <i class="fas fa-laptop-code"></i>
                    ${ip}
                </div>
                ${this.state.blockedIPs.has(ip) ? 
                    '<span class="status-badge status--block">BLOCKED</span>' : 
                    '<span class="status-badge status--alert">DETECTED</span>'}
            `;
            this.attackerIpsEl.appendChild(li);
        });
    }

    addLogEntry(data) {
        this.removeEmptyLogState();
        
        const row = this.createLogRow(data);
        this.logTableBodyEl.prepend(row);
        
        this.limitTableRows();
        this.animateNewRow(row);
    }

    removeEmptyLogState() {
        const emptyRow = this.logTableBodyEl.querySelector('.empty-state');
        if (emptyRow) emptyRow.remove();
    }

    createLogRow(data) {
        const isCorrect = this.isPredictionCorrect(data);
        const row = document.createElement('tr');
        
        if (!isCorrect) row.classList.add('log-mismatch');
        
        const actionClass = this.getActionClass(data.action);
        const confidenceClass = this.getConfidenceClass(data.score);
        
        // Format confidence as decimal between 0-1 with 3 decimal places
        const confidenceValue = typeof data.score === 'number' ? data.score.toFixed(3) : '0.000';
        
        row.innerHTML = `
            <td>${this.formatTime(data.timestamp)}</td>
            <td><i class="fas fa-desktop"></i> ${data.ip}</td>
            <td class="${confidenceClass}">${confidenceValue}</td>
            <td><span class="status-badge ${actionClass}">${data.action}</span></td>
            <td>${data.true_label}</td>
            <td>${isCorrect ? '✅ Correct' : '❌ Mismatch'}</td>
        `;
        
        return row;
    }

    isPredictionCorrect(data) {
        return (data.action === 'NORMAL' && data.true_label === 'NORMAL') || 
               ((data.action === 'ALERT' || data.action === 'BLOCK') && data.true_label === 'ATTACK');
    }

    getActionClass(action) {
        switch (action) {
            case 'BLOCK': return 'status--block';
            case 'ALERT': return 'status--alert';
            default: return 'status--normal';
        }
    }

    getConfidenceClass(score) {
        // Confidence is now between 0-1
        if (score >= 0.8) return 'confidence-high';
        if (score >= 0.5) return 'confidence-medium';
        return 'confidence-low';
    }

    formatTime(timestamp) {
        return timestamp ? 
            new Date(timestamp).toLocaleTimeString() : 
            new Date().toLocaleTimeString();
    }

    limitTableRows() {
        while (this.logTableBodyEl.children.length > 20) {
            this.logTableBodyEl.removeChild(this.logTableBodyEl.lastChild);
        }
    }

    animateNewRow(row) {
        row.classList.add('pulse');
        setTimeout(() => row.classList.remove('pulse'), 2000);
    }

    updateUIState(state) {
        switch (state) {
            case 'starting':
                this.startBtn.disabled = true;
                this.stopBtn.disabled = false;
                break;
            case 'stopped':
                this.startBtn.disabled = false;
                this.stopBtn.disabled = true;
                break;
        }
    }

    resetState() {
        this.initializeState();
        
        // Reset UI
        this.logTableBodyEl.innerHTML = 
            '<tr><td colspan="6" class="empty-state">Waiting for network events...</td></tr>';
        this.attackerIpsEl.innerHTML = '<li class="empty-state">No threats blocked yet</li>';
        
        // Reset chart
        this.eventChart.data.datasets[0].data = [0, 0, 0];
        this.eventChart.update();
        
        // Reset KPIs
        this.updateKPIs();
        
        // Reset status to initial state
        this.initializeSystemStatus();
    }

    async checkInitialStatus() {
        try {
            const response = await fetch('/status');
            const data = await response.json();
            
            if (data.status === 'RUNNING') {
                this.updateUIState('starting');
                this.updateSystemStatus('engine', 'running', 'IDS already running');
                this.updateSystemStatus('model', 'loaded', 'Model loaded');
                this.updateSystemStatus('ns3', 'connected', 'NS-3 connected');
                // Start event stream if already running
                this.startEventStream();
            }
        } catch (error) {
            console.error('Failed to check initial status:', error);
        }
    }
}

// Initialize the dashboard when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new IDSDashboard();
});